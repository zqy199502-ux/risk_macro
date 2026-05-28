# USDCNH Forecast Shiny App

This repository contains a Shiny for Python app for forecasting the USDCNH
1-month spot distribution from an FX volatility surface.

## Local run

```bash
pip install -r requirements.txt
shiny run --reload app.py
```

## Posit Connect Cloud

The app is ready for GitHub-based deployment to Posit Connect Cloud. The
standard entry point is `app.py`, and Python dependencies are listed in
`requirements.txt`.

Keep `usdcnh_vol_surface_params.csv` in the repository root to use the bundled
volatility surface, or upload a CSV in the app sidebar.
