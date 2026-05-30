# Seoul UHI LCZ Scaling Experiment

This repository contains a LightGBM experiment for estimating whether adding
Local Climate Zone (LCZ) information improves land surface temperature (LST)
prediction from remote-sensing indicators in Seoul.

The source data file is not included in this public repository. To reproduce
the experiment locally, place the CSV file at:

```text
UHI_LCZ_Seoul_2025_summer.csv
```

## Files

- `lgbm_lcz_scaling_experiment.py`: experiment script
- `gee_export_uhi_lcz_seoul.js`: Google Earth Engine script used to export the local input dataset
- `results_lgbm_lcz_scaling/learning_curve_r2.png`: exported learning-curve figure

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python lgbm_lcz_scaling_experiment.py
```

The script writes outputs to `results_lgbm_lcz_scaling/`. Only PNG figures are
tracked in Git; generated CSV, JSON, and Markdown outputs are ignored.
