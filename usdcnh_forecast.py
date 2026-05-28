#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
USDCNH 1个月即期汇率预测 Shiny 应用

本应用基于波动率曲面恢复风险中性密度，并使用 Monte Carlo 抽样生成
USDCNH 未来即期汇率分布。图表在 Shiny 页面中动态渲染，不再输出静态图片。
"""

from __future__ import annotations

import io
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.stats import norm
from shiny import App, Inputs, Outputs, Session, reactive, render, ui
from shinywidgets import output_widget, render_widget

warnings.filterwarnings("ignore")

TICKER = "USDCNH=X"
DEFAULT_FORECAST_DAYS = 30
DEFAULT_N_SIMULATIONS = 100_000
DEFAULT_N_STRIKE_GRID = 500
DEFAULT_VOL_SMOOTH_WINDOW = 51
DEFAULT_R_DOMESTIC = 0.015
DEFAULT_R_FOREIGN = 0.04
DEFAULT_SPOT = 6.7735
CSV_NAME = "usdcnh_vol_surface_params.csv"


@dataclass(frozen=True)
class ForecastResult:
    run_time: str
    spot: float
    spot_source: str
    forecast_days: int
    target_years: float
    rd: float
    rf: float
    sigma_atm_1m: float
    forward: float
    vol_df: pd.DataFrame
    surface_df: pd.DataFrame
    k_grid: np.ndarray
    q_density: np.ndarray
    cdf_vals: np.ndarray
    s_t_rnd: np.ndarray
    s_t_bs: np.ndarray
    density_integral: float
    density_mean: float
    logs: list[str]


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    trapz_func = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz_func(y, x))


def find_default_csv() -> str | None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, CSV_NAME),
        os.path.join(os.getcwd(), CSV_NAME),
        CSV_NAME,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def read_vol_surface_csv(csv_path: str | None = None) -> pd.DataFrame:
    found_path = csv_path or find_default_csv()
    if found_path is None:
        raise FileNotFoundError(
            f"波动率曲面 CSV 文件未找到: {CSV_NAME}。请上传 CSV，或将文件放在 app.py 同级目录。"
        )

    df = pd.read_csv(found_path).dropna(how="all")
    required_cols = {"tenor_label", "tenor_year", "ATM", "25RR", "25BF", "10RR", "10BF"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要列: {', '.join(sorted(missing))}")

    return df


def get_usdcnh_spot(max_retries: int = 3, sleep_seconds: int = 2) -> tuple[float, str]:
    for attempt in range(max_retries):
        try:
            ticker = yf.Ticker(TICKER)
            hist = ticker.history(period="5d", interval="1d")
            if len(hist) > 0 and not hist["Close"].isna().all():
                spot = float(hist["Close"].dropna().iloc[-1])
                hist_date = hist.index[-1].strftime("%Y-%m-%d")
                return spot, f"Yahoo Finance ({hist_date})"
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(sleep_seconds)

    try:
        import requests

        url = "https://query1.finance.yahoo.com/v8/finance/chart/USDCNH=X"
        params = {"range": "5d", "interval": "1d"}
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        result = response.json()["chart"]["result"][0]
        close_prices = result["indicators"]["quote"][0]["close"]
        spot = float([price for price in close_prices if price is not None][-1])
        return spot, "Yahoo Finance API fallback"
    except Exception:
        return DEFAULT_SPOT, "备用市场近似值"


def parse_vol_surface(vol_df: pd.DataFrame, spot: float, rd: float, rf: float) -> pd.DataFrame:
    surface_points: list[tuple[float, float, float, float]] = []

    for _, row in vol_df.iterrows():
        tenor_year = row["tenor_year"]
        if pd.isna(tenor_year) or pd.isna(row["ATM"]):
            continue

        atm_vol = row["ATM"] / 100.0
        k_atm = delta_to_strike(0.50, spot, tenor_year, rd, rf, atm_vol, "call")
        surface_points.append((tenor_year, k_atm, atm_vol, 0.50))

        if not pd.isna(row.get("25RR")) and not pd.isna(row.get("25BF")):
            rr25 = row["25RR"] / 100.0
            bf25 = row["25BF"] / 100.0
            vol_put25 = atm_vol + bf25 - 0.5 * rr25
            vol_call25 = atm_vol + bf25 + 0.5 * rr25
            surface_points.append(
                (tenor_year, delta_to_strike(-0.25, spot, tenor_year, rd, rf, vol_put25, "put"), vol_put25, 0.25)
            )
            surface_points.append(
                (tenor_year, delta_to_strike(0.25, spot, tenor_year, rd, rf, vol_call25, "call"), vol_call25, 0.75)
            )

        if not pd.isna(row.get("10RR")) and not pd.isna(row.get("10BF")):
            rr10 = row["10RR"] / 100.0
            bf10 = row["10BF"] / 100.0
            vol_put10 = atm_vol + bf10 - 0.5 * rr10
            vol_call10 = atm_vol + bf10 + 0.5 * rr10
            surface_points.append(
                (tenor_year, delta_to_strike(-0.10, spot, tenor_year, rd, rf, vol_put10, "put"), vol_put10, 0.10)
            )
            surface_points.append(
                (tenor_year, delta_to_strike(0.10, spot, tenor_year, rd, rf, vol_call10, "call"), vol_call10, 0.90)
            )

    if not surface_points:
        raise ValueError("波动率曲面没有可用数据点。")

    return pd.DataFrame(surface_points, columns=["T", "K", "vol", "delta"])


def delta_to_strike(
    delta: float,
    spot: float,
    tenor_year: float,
    rd: float,
    rf: float,
    sigma: float,
    opt_type: str = "call",
) -> float:
    omega = 1 if opt_type == "call" else -1
    abs_delta = abs(delta)
    nd1_target = np.clip(abs_delta * np.exp(rf * tenor_year), 1e-8, 1 - 1e-8)
    d1 = omega * norm.ppf(nd1_target)
    return float(
        spot
        * np.exp((rd - rf + 0.5 * sigma**2) * tenor_year - sigma * np.sqrt(tenor_year) * d1)
    )


def build_volatility_function(surface_df: pd.DataFrame, spot: float):
    tenors = sorted(surface_df["T"].unique())
    tenor_data: dict[float, tuple[str, Any]] = {}

    for tenor_year in tenors:
        subset = surface_df[surface_df["T"] == tenor_year].sort_values("K")
        log_moneyness = np.log(subset["K"].values / spot)
        vols = subset["vol"].values
        unique_k, unique_idx = np.unique(log_moneyness, return_index=True)
        unique_vols = vols[unique_idx]

        if len(unique_k) >= 2:
            tenor_data[tenor_year] = (
                "pchip",
                interpolate.PchipInterpolator(unique_k, unique_vols, extrapolate=True),
            )
        else:
            tenor_data[tenor_year] = ("const", float(unique_vols[0]))

    def vol_func(strike: float, tenor_year: float) -> float:
        k = np.log(strike / spot)
        if tenor_year <= tenors[0]:
            model_type, model = tenor_data[tenors[0]]
            vol = float(model(k)) if model_type == "pchip" else float(model)
        elif tenor_year >= tenors[-1]:
            model_type, model = tenor_data[tenors[-1]]
            vol = float(model(k)) if model_type == "pchip" else float(model)
        else:
            idx = np.searchsorted(tenors, tenor_year)
            t_lo, t_hi = tenors[idx - 1], tenors[idx]
            model_lo = tenor_data[t_lo]
            model_hi = tenor_data[t_hi]
            vol_lo = float(model_lo[1](k)) if model_lo[0] == "pchip" else float(model_lo[1])
            vol_hi = float(model_hi[1](k)) if model_hi[0] == "pchip" else float(model_hi[1])
            weight = (tenor_year - t_lo) / (t_hi - t_lo)
            vol = vol_lo * (1 - weight) + vol_hi * weight

        return float(np.clip(vol, 0.001, 1.0))

    return vol_func, tenors


def bs_call(spot: float, strike: float, tenor_year: float, rd: float, rf: float, sigma: float) -> float:
    if tenor_year <= 0 or sigma <= 0:
        return max(spot - strike, 0.0)

    d1 = (
        np.log(spot / strike) + (rd - rf + 0.5 * sigma**2) * tenor_year
    ) / (sigma * np.sqrt(tenor_year))
    d2 = d1 - sigma * np.sqrt(tenor_year)
    return float(
        spot * np.exp(-rf * tenor_year) * norm.cdf(d1)
        - strike * np.exp(-rd * tenor_year) * norm.cdf(d2)
    )


def extract_risk_neutral_density(
    spot: float,
    target_years: float,
    rd: float,
    rf: float,
    vol_func,
    n_grid: int,
    smooth_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    k_grid = np.linspace(spot * 0.70, spot * 1.30, n_grid)
    vols = np.array([vol_func(strike, target_years) for strike in k_grid])
    calls = np.array(
        [bs_call(spot, strike, target_years, rd, rf, vol) for strike, vol in zip(k_grid, vols)]
    )

    window = smooth_window if smooth_window % 2 == 1 else smooth_window + 1
    if len(calls) >= window and window >= 5:
        calls_smooth = savgol_filter(calls, window, 3)
    else:
        calls_smooth = calls

    dc_dk = np.gradient(calls_smooth, k_grid)
    d2c_dk2 = np.gradient(dc_dk, k_grid)
    q_raw = np.maximum(np.exp(rd * target_years) * d2c_dk2, 0)
    raw_integral = _trapz(q_raw, k_grid)
    if raw_integral <= 0:
        raise ValueError("风险中性密度归一化失败，请检查输入波动率曲面。")

    q_raw = q_raw / raw_integral
    q_smooth = np.maximum(gaussian_filter1d(q_raw, sigma=3), 0)
    q_smooth = q_smooth / _trapz(q_smooth, k_grid)
    cdf_vals = np.cumsum(q_smooth) * (k_grid[1] - k_grid[0])
    cdf_vals = np.clip(cdf_vals, 0, 1)

    density_integral = _trapz(q_smooth, k_grid)
    density_mean = _trapz(k_grid * q_smooth, k_grid)
    return k_grid, q_smooth, cdf_vals, density_integral, density_mean


def monte_carlo_simulation(
    k_grid: np.ndarray,
    cdf_vals: np.ndarray,
    n_sims: int,
    seed: int,
) -> np.ndarray:
    unique_cdf, unique_idx = np.unique(cdf_vals, return_index=True)
    mask = np.diff(unique_cdf, prepend=0) > 0
    unique_cdf = unique_cdf[mask]
    unique_k = k_grid[unique_idx[mask]]
    if len(unique_cdf) < 2:
        raise ValueError("CDF 数据点不足，无法构建逆变换。")

    inv_cdf = interpolate.interp1d(
        unique_cdf,
        unique_k,
        kind="linear",
        fill_value=(k_grid[0], k_grid[-1]),
        bounds_error=False,
    )
    rng = np.random.default_rng(seed)
    s_t = inv_cdf(rng.uniform(0, 1, n_sims))
    return s_t[(s_t > 0.1) & (s_t < 100)]


def black_scholes_mc(
    spot: float,
    target_years: float,
    rd: float,
    rf: float,
    sigma_atm: float,
    n_paths: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    drift = (rd - rf - 0.5 * sigma_atm**2) * target_years
    diffusion = sigma_atm * np.sqrt(target_years) * rng.standard_normal(n_paths)
    return spot * np.exp(drift + diffusion)


def run_forecast(
    vol_df: pd.DataFrame,
    spot: float,
    spot_source: str,
    forecast_days: int,
    n_simulations: int,
    n_strike_grid: int,
    smooth_window: int,
    rd: float,
    rf: float,
    seed: int,
) -> ForecastResult:
    logs = [
        f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"波动率曲面期限: {', '.join(vol_df['tenor_label'].dropna().astype(str).values)}",
        f"即期汇率来源: {spot_source}",
    ]

    target_years = forecast_days / 365.0
    surface_df = parse_vol_surface(vol_df, spot, rd, rf)
    vol_func, _ = build_volatility_function(surface_df, spot)

    if "1M" not in set(vol_df["tenor_label"].astype(str)):
        raise ValueError("CSV 中必须包含 tenor_label 为 1M 的行，用于读取 1M ATM 波动率。")

    sigma_atm_1m = float(vol_df[vol_df["tenor_label"].astype(str) == "1M"]["ATM"].iloc[0]) / 100.0
    forward = float(spot * np.exp((rd - rf) * target_years))
    k_grid, q_density, cdf_vals, density_integral, density_mean = extract_risk_neutral_density(
        spot,
        target_years,
        rd,
        rf,
        vol_func,
        n_strike_grid,
        smooth_window,
    )
    s_t_rnd = monte_carlo_simulation(k_grid, cdf_vals, n_simulations, seed)
    s_t_bs = black_scholes_mc(spot, target_years, rd, rf, sigma_atm_1m, min(n_simulations, 50_000), seed)

    logs.extend(
        [
            f"预测期限: {forecast_days} 天 (T={target_years:.4f} 年)",
            f"1M ATM 波动率: {sigma_atm_1m * 100:.3f}%",
            f"风险中性密度积分: {density_integral:.6f}",
            f"风险中性期望: {density_mean:.4f}，理论远期: {forward:.4f}",
            f"Monte Carlo 有效样本: {len(s_t_rnd):,}",
        ]
    )

    return ForecastResult(
        run_time=logs[0].replace("运行时间: ", ""),
        spot=spot,
        spot_source=spot_source,
        forecast_days=forecast_days,
        target_years=target_years,
        rd=rd,
        rf=rf,
        sigma_atm_1m=sigma_atm_1m,
        forward=forward,
        vol_df=vol_df,
        surface_df=surface_df,
        k_grid=k_grid,
        q_density=q_density,
        cdf_vals=cdf_vals,
        s_t_rnd=s_t_rnd,
        s_t_bs=s_t_bs,
        density_integral=density_integral,
        density_mean=density_mean,
        logs=logs,
    )


def summary_frame(result: ForecastResult) -> pd.DataFrame:
    pct_levels = list(range(1, 100))
    rnd_pcts = np.percentile(result.s_t_rnd, pct_levels)
    bs_pcts = np.percentile(result.s_t_bs, pct_levels)
    rows = pd.DataFrame(
        {
            "percentile": [f"{p}%" for p in pct_levels],
            "RND_forecast": rnd_pcts,
            "BS_forecast": bs_pcts,
            "deviation_from_spot_RND": rnd_pcts - result.spot,
            "deviation_from_spot_BS": bs_pcts - result.spot,
        }
    )
    summary = pd.DataFrame(
        {
            "percentile": ["mean", "std", "min", "max", "current_spot", "forward"],
            "RND_forecast": [
                np.mean(result.s_t_rnd),
                np.std(result.s_t_rnd),
                np.min(result.s_t_rnd),
                np.max(result.s_t_rnd),
                result.spot,
                result.forward,
            ],
            "BS_forecast": [
                np.mean(result.s_t_bs),
                np.std(result.s_t_bs),
                np.min(result.s_t_bs),
                np.max(result.s_t_bs),
                result.spot,
                result.forward,
            ],
            "deviation_from_spot_RND": ["", "", "", "", "", ""],
            "deviation_from_spot_BS": ["", "", "", "", "", ""],
        }
    )
    return pd.concat([summary, rows], ignore_index=True)


def build_report_text(result: ForecastResult) -> str:
    pct_levels = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    pct_values = np.percentile(result.s_t_rnd, pct_levels)
    prob_up = np.mean(result.s_t_rnd > result.spot)
    prob_down = 1 - prob_up
    v_25, v_50, v_75 = np.percentile(result.s_t_rnd, [25, 50, 75])

    lines = [
        "=" * 70,
        "USDCNH 1个月即期汇率预测报告",
        "=" * 70,
        f"当前即期汇率: {result.spot:.4f}",
        f"即期汇率来源: {result.spot_source}",
        f"预测期限: {result.forecast_days}天 (T={result.target_years:.4f}年)",
        f"1M ATM波动率: {result.sigma_atm_1m * 100:.2f}%",
        f"理论远期价格: {result.forward:.4f}",
        "",
        f"{'方法':<24} {'均值':>8} {'中位数':>8} {'标准差':>8}",
        "-" * 56,
        (
            f"{'风险中性密度抽样':<24}"
            f"{np.mean(result.s_t_rnd):>8.4f} "
            f"{np.median(result.s_t_rnd):>8.4f} "
            f"{np.std(result.s_t_rnd):>8.4f}"
        ),
        (
            f"{'Black-Scholes GBM':<24}"
            f"{np.mean(result.s_t_bs):>8.4f} "
            f"{np.median(result.s_t_bs):>8.4f} "
            f"{np.std(result.s_t_bs):>8.4f}"
        ),
        "",
        "综合预测分位数 (风险中性密度)",
        "-" * 46,
        f"{'分位数':>6} | {'汇率预测':>10} | {'偏离当前':>10} | {'累计概率':>8}",
    ]

    for pct, value in zip(pct_levels, pct_values):
        marker = " <- 中位数" if pct == 50 else " <- 最可能区间" if pct == 75 else ""
        lines.append(
            f"{str(pct) + '%':>6} | {value:>10.4f} | {value - result.spot:>+10.4f} | {pct / 100:>7.0%}{marker}"
        )

    lines.extend(
        [
            "",
            "主要预测区间",
            "-" * 46,
        ]
    )
    for low, high in [(5, 95), (10, 90), (25, 75)]:
        low_value, high_value = np.percentile(result.s_t_rnd, [low, high])
        lines.append(
            f"{low}%-{high}% 置信区间: [{low_value:.4f}, {high_value:.4f}] "
            f"(宽度: {high_value - low_value:.4f})"
        )

    lines.extend(
        [
            "",
            "涨跌概率",
            "-" * 46,
            f"上涨概率 (S_T > S0): {prob_up * 100:.1f}%",
            f"下跌概率 (S_T < S0): {prob_down * 100:.1f}%",
            "",
            "关键技术水平预测",
            "-" * 46,
            f"强支撑位 (25%分位): {v_25:.4f}",
            f"预期中枢 (50%分位): {v_50:.4f}",
            f"强阻力位 (75%分位): {v_75:.4f}",
            "",
            "模型说明",
            "-" * 46,
            "本模型基于市场隐含波动率曲面，通过 Breeden-Litzenberger 公式提取风险中性密度，",
            "并使用 Monte Carlo 模拟生成预测分布。结果反映当前期权市场隐含的一段期限后汇率分布。",
        ]
    )
    return "\n".join(lines)


def make_density_plot(result: ForecastResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.k_grid,
            y=result.q_density,
            mode="lines",
            fill="tozeroy",
            name="Risk-Neutral Density",
            line=dict(color="#5b5fc7", width=2),
        )
    )
    fig.add_vline(x=result.spot, line_color="#d62728", line_dash="dash", annotation_text=f"Spot {result.spot:.4f}")
    fig.add_vline(
        x=result.forward,
        line_color="#ff7f0e",
        line_dash="dash",
        annotation_text=f"Fwd {result.forward:.4f}",
    )
    fig.add_vline(
        x=float(np.median(result.s_t_rnd)),
        line_color="#2ca02c",
        line_dash="dot",
        annotation_text=f"Median {np.median(result.s_t_rnd):.4f}",
    )
    fig.update_layout(
        title="风险中性密度",
        xaxis_title="未来即期汇率",
        yaxis_title="概率密度",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=40),
    )
    fig.update_xaxes(range=[result.spot * 0.85, result.spot * 1.15])
    return fig


def make_histogram_plot(result: ForecastResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=result.s_t_rnd,
            histnorm="probability density",
            nbinsx=80,
            name="RND Sampling",
            marker_color="#3568a8",
            opacity=0.68,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=result.s_t_bs,
            histnorm="probability density",
            nbinsx=80,
            name="Black-Scholes",
            marker_color="#e07a5f",
            opacity=0.48,
        )
    )
    fig.add_vline(x=result.spot, line_color="#d62728", line_dash="dash", annotation_text=f"S0 {result.spot:.4f}")
    fig.add_vline(
        x=float(np.median(result.s_t_rnd)),
        line_color="#3568a8",
        annotation_text=f"RND Median {np.median(result.s_t_rnd):.4f}",
    )
    fig.update_layout(
        title="Monte Carlo 分布对比",
        xaxis_title="未来即期汇率",
        yaxis_title="密度",
        barmode="overlay",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=40),
    )
    fig.update_xaxes(range=[result.spot * 0.85, result.spot * 1.15])
    return fig


def make_smile_plot(result: ForecastResult) -> go.Figure:
    one_month = result.vol_df[result.vol_df["tenor_label"].astype(str) == "1M"].iloc[0]
    rr25 = one_month["25RR"] / 100.0
    bf25 = one_month["25BF"] / 100.0
    strikes = np.linspace(result.spot * 0.85, result.spot * 1.15, 160)
    vols = []
    for strike in strikes:
        log_moneyness = np.log(strike / result.spot)
        vol = result.sigma_atm_1m + (rr25 * 0.5) * log_moneyness + (bf25 * 2) * log_moneyness**2
        vols.append(float(np.clip(vol, 0.005, 1.0)) * 100)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=vols,
            mode="lines",
            name="1M Smile",
            line=dict(color="#26667f", width=2),
        )
    )
    fig.add_vline(x=result.spot, line_color="#d62728", line_dash="dash", annotation_text="Spot")
    fig.update_layout(
        title=f"1M 波动率微笑 (ATM={result.sigma_atm_1m * 100:.2f}%)",
        xaxis_title="Strike",
        yaxis_title="隐含波动率 (%)",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=40),
    )
    return fig


def make_quantile_plot(result: ForecastResult) -> go.Figure:
    pct_labels = ["5%", "25%", "50%", "75%", "95%"]
    pct_values = np.percentile(result.s_t_rnd, [5, 25, 50, 75, 95])
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pct_labels,
            y=pct_values,
            text=[f"{value:.4f}" for value in pct_values],
            textposition="outside",
            marker_color=["#c24a3a", "#e3a249", "#3c8d63", "#e3a249", "#c24a3a"],
            name="Forecast Quantiles",
        )
    )
    fig.add_hline(
        y=result.spot,
        line_color="#d62728",
        line_dash="dash",
        annotation_text=f"Current {result.spot:.4f}",
    )
    fig.update_layout(
        title="风险中性密度预测分位数",
        xaxis_title="分位数",
        yaxis_title="汇率",
        template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=40),
        showlegend=False,
    )
    fig.update_yaxes(range=[min(min(pct_values), result.spot) * 0.985, max(max(pct_values), result.spot) * 1.015])
    return fig


app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.style(
            """
            body { background: #f7f8fb; color: #172033; }
            .app-shell { max-width: 1440px; margin: 0 auto; padding: 18px 12px 32px; }
            .topbar {
                display: flex; align-items: flex-start; justify-content: space-between;
                gap: 18px; margin-bottom: 18px;
            }
            .title-block h1 { font-size: 26px; margin: 0 0 6px; font-weight: 720; }
            .title-block p { margin: 0; color: #5b657a; }
            .panel {
                background: #ffffff; border: 1px solid #e5e8f0; border-radius: 8px;
                padding: 16px; box-shadow: 0 8px 24px rgba(23, 32, 51, 0.04);
            }
            .metric-grid {
                display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 12px; margin-bottom: 16px;
            }
            .metric { background: #ffffff; border: 1px solid #e5e8f0; border-radius: 8px; padding: 14px; }
            .metric-label { color: #68738a; font-size: 12px; margin-bottom: 6px; }
            .metric-value { color: #172033; font-size: 22px; font-weight: 720; }
            .plot-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
            .plot-card { min-height: 430px; }
            .report-box pre { white-space: pre-wrap; font-size: 13px; line-height: 1.55; }
            .shiny-input-container { width: 100%; }
            @media (max-width: 980px) {
                .topbar { display: block; }
                .metric-grid, .plot-grid { grid-template-columns: 1fr; }
            }
            """
        )
    ),
    ui.div(
        {"class": "app-shell"},
        ui.div(
            {"class": "topbar"},
            ui.div(
                {"class": "title-block"},
                ui.h1("USDCNH 1个月即期汇率预测"),
                ui.p("基于波动率曲面、Breeden-Litzenberger 风险中性密度和 Monte Carlo 抽样"),
            ),
            ui.div(
                {"style": "min-width: 220px; text-align: right; color: #68738a;"},
                ui.output_text("run_stamp"),
            ),
        ),
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("模型参数"),
                ui.input_file("vol_file", "上传波动率曲面 CSV", accept=[".csv"], multiple=False),
                ui.input_radio_buttons(
                    "spot_mode",
                    "即期汇率",
                    {"auto": "自动获取 Yahoo Finance", "manual": "手动输入"},
                    selected="auto",
                ),
                ui.input_numeric("manual_spot", "手动即期汇率", DEFAULT_SPOT, min=0.1, step=0.0001),
                ui.input_numeric("forecast_days", "预测天数", DEFAULT_FORECAST_DAYS, min=1, max=365, step=1),
                ui.input_numeric("n_simulations", "Monte Carlo 次数", DEFAULT_N_SIMULATIONS, min=1_000, max=500_000, step=1_000),
                ui.input_numeric("n_strike_grid", "Strike 网格密度", DEFAULT_N_STRIKE_GRID, min=101, max=2_001, step=50),
                ui.input_numeric("smooth_window", "平滑窗口(奇数)", DEFAULT_VOL_SMOOTH_WINDOW, min=5, max=201, step=2),
                ui.input_numeric("rd", "人民币利率 CNH", DEFAULT_R_DOMESTIC, min=-0.1, max=0.2, step=0.001),
                ui.input_numeric("rf", "美元利率 USD", DEFAULT_R_FOREIGN, min=-0.1, max=0.2, step=0.001),
                ui.input_numeric("seed", "随机种子", 42, min=1, max=1_000_000, step=1),
                ui.input_action_button("run", "运行预测", class_="btn-primary"),
                ui.hr(),
                ui.download_button("download_results", "下载预测明细 CSV"),
                width=330,
            ),
            ui.div(
                ui.output_ui("error_message"),
                ui.div(
                    {"class": "metric-grid"},
                    ui.div({"class": "metric"}, ui.div("即期汇率", class_="metric-label"), ui.div(ui.output_text("metric_spot"), class_="metric-value")),
                    ui.div({"class": "metric"}, ui.div("理论远期", class_="metric-label"), ui.div(ui.output_text("metric_forward"), class_="metric-value")),
                    ui.div({"class": "metric"}, ui.div("1M ATM Vol", class_="metric-label"), ui.div(ui.output_text("metric_vol"), class_="metric-value")),
                    ui.div({"class": "metric"}, ui.div("上涨概率", class_="metric-label"), ui.div(ui.output_text("metric_prob_up"), class_="metric-value")),
                ),
                ui.div(
                    {"class": "plot-grid"},
                    ui.div({"class": "panel plot-card"}, output_widget("density_plot")),
                    ui.div({"class": "panel plot-card"}, output_widget("histogram_plot")),
                    ui.div({"class": "panel plot-card"}, output_widget("smile_plot")),
                    ui.div({"class": "panel plot-card"}, output_widget("quantile_plot")),
                ),
                ui.br(),
                ui.div(
                    {"class": "panel report-box"},
                    ui.h4("文字报告"),
                    ui.output_text_verbatim("report_text"),
                ),
                ui.br(),
                ui.div(
                    {"class": "panel report-box"},
                    ui.h4("运行日志"),
                    ui.output_text_verbatim("log_text"),
                ),
            ),
        ),
    ),
)


def server(input: Inputs, output: Outputs, session: Session):
    @reactive.calc
    def uploaded_csv_path() -> str | None:
        file_info = input.vol_file()
        if not file_info:
            return None
        return file_info[0]["datapath"]

    @reactive.calc
    @reactive.event(input.run, ignore_none=False)
    def forecast_result() -> ForecastResult | Exception:
        try:
            vol_df = read_vol_surface_csv(uploaded_csv_path())
            if input.spot_mode() == "manual":
                spot = float(input.manual_spot())
                spot_source = "手动输入"
            else:
                spot, spot_source = get_usdcnh_spot()

            return run_forecast(
                vol_df=vol_df,
                spot=spot,
                spot_source=spot_source,
                forecast_days=int(input.forecast_days()),
                n_simulations=int(input.n_simulations()),
                n_strike_grid=int(input.n_strike_grid()),
                smooth_window=int(input.smooth_window()),
                rd=float(input.rd()),
                rf=float(input.rf()),
                seed=int(input.seed()),
            )
        except Exception as exc:
            return exc

    def require_result() -> ForecastResult:
        result = forecast_result()
        if isinstance(result, Exception):
            raise result
        return result

    @output
    @render.ui
    def error_message():
        result = forecast_result()
        if not isinstance(result, Exception):
            return None
        return ui.div(
            {"class": "alert alert-danger"},
            ui.strong("运行失败："),
            str(result),
        )

    @output
    @render.text
    def run_stamp():
        result = forecast_result()
        if isinstance(result, Exception):
            return "等待有效结果"
        return f"最近运行: {result.run_time}"

    @output
    @render.text
    def metric_spot():
        return f"{require_result().spot:.4f}"

    @output
    @render.text
    def metric_forward():
        return f"{require_result().forward:.4f}"

    @output
    @render.text
    def metric_vol():
        return f"{require_result().sigma_atm_1m * 100:.2f}%"

    @output
    @render.text
    def metric_prob_up():
        result = require_result()
        return f"{np.mean(result.s_t_rnd > result.spot) * 100:.1f}%"

    @output
    @render_widget
    def density_plot():
        return make_density_plot(require_result())

    @output
    @render_widget
    def histogram_plot():
        return make_histogram_plot(require_result())

    @output
    @render_widget
    def smile_plot():
        return make_smile_plot(require_result())

    @output
    @render_widget
    def quantile_plot():
        return make_quantile_plot(require_result())

    @output
    @render.text
    def report_text():
        return build_report_text(require_result())

    @output
    @render.text
    def log_text():
        return "\n".join(require_result().logs)

    @render.download(filename="usdcnh_forecast_results.csv")
    def download_results():
        csv_buffer = io.StringIO()
        summary_frame(require_result()).to_csv(csv_buffer, index=False, encoding="utf-8-sig")
        yield csv_buffer.getvalue()


app = App(app_ui, server)


if __name__ == "__main__":
    app.run()
