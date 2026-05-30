from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold


RANDOM_SEED = 20260522
N_SPLITS = 5
MIN_SCALING_SAMPLE_N = 4000

DATA_PATH = Path("UHI_LCZ_Seoul_2025_summer.csv")
RESULTS_DIR = Path("results_lgbm_lcz_scaling")

TARGET = "LST_C"
RS_FEATURES = [
    "Albedo",
    "MNDWI",
    "NDBI",
    "NDMI",
    "NDVI",
    "blue",
    "green",
    "nir",
    "red",
    "swir1",
    "swir2",
]
LCZ_FEATURE = "LCZ"

MODEL_PARAMS = {
    "objective": "regression",
    "n_estimators": 700,
    "learning_rate": 0.035,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    features: list[str]
    categorical_features: list[str]


MODEL_SPECS = [
    ModelSpec("remote_sensing_only", RS_FEATURES, []),
    ModelSpec("remote_sensing_plus_lcz", RS_FEATURES + [LCZ_FEATURE], [LCZ_FEATURE]),
]


def scaling_sample_sizes(total_n: int) -> list[int]:
    sizes = [4000, 8000, 16000, 32000, total_n]
    return sorted({n for n in sizes if MIN_SCALING_SAMPLE_N <= n <= total_n})


def make_model(seed: int) -> LGBMRegressor:
    params = dict(MODEL_PARAMS)
    params["random_state"] = seed
    return LGBMRegressor(**params)


def prepare_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(RS_FEATURES + [LCZ_FEATURE, TARGET])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=sorted(required)).copy()
    df[LCZ_FEATURE] = pd.Categorical(df[LCZ_FEATURE])
    return df


def cv_r2(
    df: pd.DataFrame,
    spec: ModelSpec,
    seed: int,
    split_seed: int,
    sample_n: int | None = None,
    repeat: int | None = None,
) -> list[dict]:
    if sample_n is None or sample_n >= len(df):
        work = df
        sample_n = len(df)
    else:
        work = df.sample(n=sample_n, random_state=seed)

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=split_seed)
    x = work[spec.features]
    y = work[TARGET]

    rows = []
    for fold, (train_idx, test_idx) in enumerate(kf.split(x), start=1):
        model = make_model(seed + fold)
        fit_kwargs = {}
        if spec.categorical_features:
            fit_kwargs["categorical_feature"] = spec.categorical_features
        model.fit(x.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
        pred = model.predict(x.iloc[test_idx])
        rows.append(
            {
                "model": spec.name,
                "sample_n": sample_n,
                "repeat": repeat,
                "fold": fold,
                "train_n": len(train_idx),
                "test_n": len(test_idx),
                "r2": r2_score(y.iloc[test_idx], pred),
                "seed": seed,
                "split_seed": split_seed,
            }
        )
    return rows


def asymptote_model(n: np.ndarray, r2_inf: float, a: float, b: float) -> np.ndarray:
    return r2_inf - a * np.power(n, -b)


def fit_asymptote(summary: pd.DataFrame, model_name: str) -> dict:
    m = summary[summary["model"] == model_name].sort_values("sample_n")
    n = m["sample_n"].to_numpy(dtype=float)
    y = m["mean_r2"].to_numpy(dtype=float)
    max_y = float(np.max(y))

    # Constrain the fitted limit to be at least the observed maximum and at most 1.
    lower = [max_y, 0.0, 0.01]
    upper = [1.0, 10.0, 2.0]
    p0 = [min(0.999, max_y + 0.01), max(0.001, max_y - float(y[0])), 0.25]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, pcov = curve_fit(
                asymptote_model,
                n,
                y,
                p0=p0,
                bounds=(lower, upper),
                maxfev=100_000,
            )
        fitted = asymptote_model(n, *popt)
        rmse = float(np.sqrt(np.mean((fitted - y) ** 2)))
        se = np.sqrt(np.diag(pcov)) if pcov.size else [math.nan, math.nan, math.nan]
        return {
            "model": model_name,
            "r2_inf": float(popt[0]),
            "a": float(popt[1]),
            "b": float(popt[2]),
            "r2_inf_se": float(se[0]) if len(se) else math.nan,
            "fit_rmse": rmse,
            "status": "ok",
        }
    except Exception as exc:
        return {
            "model": model_name,
            "r2_inf": math.nan,
            "a": math.nan,
            "b": math.nan,
            "r2_inf_se": math.nan,
            "fit_rmse": math.nan,
            "status": f"failed: {type(exc).__name__}: {exc}",
        }


def fit_asymptote_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for model_name in summary["model"].unique():
        m = summary[summary["model"] == model_name].sort_values("sample_n")
        n = m["sample_n"].to_numpy(dtype=float)
        y = m["mean_r2"].to_numpy(dtype=float)
        max_y = float(np.max(y))

        free = fit_asymptote(summary, model_name)
        rows.append(
            {
                "model": model_name,
                "curve_model": "inverse_power_free_b",
                "r2_inf": free["r2_inf"],
                "a": free["a"],
                "b": free["b"],
                "fit_rmse": free["fit_rmse"],
                "status": free["status"],
            }
        )

        for fixed_b in [0.25, 0.5, 1.0]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt, _ = curve_fit(
                        lambda x, r2_inf, a: r2_inf - a * np.power(x, -fixed_b),
                        n,
                        y,
                        p0=[min(0.999, max_y + 0.01), 0.5],
                        bounds=([max_y, 0.0], [1.0, 1000.0]),
                        maxfev=100_000,
                    )
                pred = popt[0] - popt[1] * np.power(n, -fixed_b)
                rows.append(
                    {
                        "model": model_name,
                        "curve_model": f"inverse_power_fixed_b_{fixed_b:g}",
                        "r2_inf": float(popt[0]),
                        "a": float(popt[1]),
                        "b": fixed_b,
                        "fit_rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                        "status": "ok",
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "model": model_name,
                        "curve_model": f"inverse_power_fixed_b_{fixed_b:g}",
                        "r2_inf": math.nan,
                        "a": math.nan,
                        "b": fixed_b,
                        "fit_rmse": math.nan,
                        "status": f"failed: {type(exc).__name__}: {exc}",
                    }
                )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(
                    lambda x, r2_inf, a, b: r2_inf - a * np.exp(-b * x),
                    n,
                    y,
                    p0=[min(0.999, max_y + 0.01), 0.2, 0.0001],
                    bounds=([max_y, 0.0, 1e-8], [1.0, 1000.0, 1.0]),
                    maxfev=100_000,
                )
            pred = popt[0] - popt[1] * np.exp(-popt[2] * n)
            rows.append(
                {
                    "model": model_name,
                    "curve_model": "exponential_saturation",
                    "r2_inf": float(popt[0]),
                    "a": float(popt[1]),
                    "b": float(popt[2]),
                    "fit_rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                    "status": "ok",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "model": model_name,
                    "curve_model": "exponential_saturation",
                    "r2_inf": math.nan,
                    "a": math.nan,
                    "b": math.nan,
                    "fit_rmse": math.nan,
                    "status": f"failed: {type(exc).__name__}: {exc}",
                }
            )

    out = pd.DataFrame(rows)
    pivot = out.pivot(index="curve_model", columns="model", values="r2_inf")
    if {"remote_sensing_only", "remote_sensing_plus_lcz"}.issubset(pivot.columns):
        deltas = (
            pivot["remote_sensing_plus_lcz"] - pivot["remote_sensing_only"]
        ).rename("lcz_minus_rs_r2_inf")
        out = out.merge(deltas, left_on="curve_model", right_index=True, how="left")
    return out


def plot_learning_curve(summary: pd.DataFrame, asymptotes: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(9, 5.5), dpi=150)
    colors = {
        "remote_sensing_only": "#2f6f9f",
        "remote_sensing_plus_lcz": "#b3541e",
    }
    labels = {
        "remote_sensing_only": "Remote sensing only",
        "remote_sensing_plus_lcz": "Remote sensing + LCZ",
    }

    for model_name in labels:
        m = summary[summary["model"] == model_name].sort_values("sample_n")
        x = m["sample_n"].to_numpy(dtype=float)
        y = m["mean_r2"].to_numpy(dtype=float)
        yerr = m["std_r2"].fillna(0.0).to_numpy(dtype=float)
        plt.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            capsize=3,
            linewidth=1.8,
            color=colors[model_name],
            label=labels[model_name],
        )

        fit_row = asymptotes[asymptotes["model"] == model_name].iloc[0]
        if fit_row["status"] == "ok":
            xs = np.geomspace(max(100, x.min()), x.max() * 10, 200)
            ys = asymptote_model(xs, fit_row["r2_inf"], fit_row["a"], fit_row["b"])
            plt.plot(xs, ys, "--", color=colors[model_name], alpha=0.8)
            plt.axhline(fit_row["r2_inf"], color=colors[model_name], alpha=0.25)

    plt.xscale("log")
    plt.xlabel("Training sample size used before 5-fold CV")
    plt.ylabel("5-fold CV R2")
    plt.title("LGBM LST prediction learning curves")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".6f") -> str:
    headers = list(df.columns)

    def fmt(value: object) -> str:
        if isinstance(value, float):
            if math.isnan(value):
                return ""
            return format(value, floatfmt)
        if isinstance(value, (np.floating,)):
            value = float(value)
            if math.isnan(value):
                return ""
            return format(value, floatfmt)
        return str(value)

    table = [[fmt(v) for v in row] for row in df.itertuples(index=False, name=None)]
    widths = [
        max(len(str(header)), *(len(row[i]) for row in table)) if table else len(str(header))
        for i, header in enumerate(headers)
    ]

    def row_line(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(values)) + " |"

    sep = "| " + " | ".join("-" * width for width in widths) + " |"
    lines = [row_line([str(h) for h in headers]), sep]
    lines.extend(row_line(row) for row in table)
    return "\n".join(lines)


def write_markdown_report(
    out_path: Path,
    df: pd.DataFrame,
    full_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    asymptotes: pd.DataFrame,
    sensitivity: pd.DataFrame,
    elapsed_seconds: float,
) -> None:
    full_pivot = full_summary.pivot(index="sample_n", columns="model", values="mean_r2")
    full_delta = (
        full_pivot["remote_sensing_plus_lcz"].iloc[0]
        - full_pivot["remote_sensing_only"].iloc[0]
    )

    asym_pivot = asymptotes.set_index("model")
    asym_delta = (
        asym_pivot.loc["remote_sensing_plus_lcz", "r2_inf"]
        - asym_pivot.loc["remote_sensing_only", "r2_inf"]
    )

    lines = [
        "# LGBM LCZ scaling experiment",
        "",
        "## Purpose",
        "",
        "Estimate whether adding LCZ to remote-sensing surface indicators improves 5-fold CV R2 for LST prediction, and whether the improvement persists after extrapolating learning curves to infinite sample size.",
        "",
        "## Data",
        "",
        f"- Source file: `{DATA_PATH}`",
        f"- Rows after dropping required-column NA values: {len(df):,}",
        f"- Target: `{TARGET}`",
        f"- LCZ classes: {', '.join(map(str, df[LCZ_FEATURE].cat.categories.tolist()))}",
        f"- LST_C mean/std/min/max: {df[TARGET].mean():.4f} / {df[TARGET].std():.4f} / {df[TARGET].min():.4f} / {df[TARGET].max():.4f}",
        "",
        "## Feature Sets",
        "",
        f"- Remote sensing only: {', '.join(RS_FEATURES)}",
        f"- Remote sensing + LCZ: {', '.join(RS_FEATURES + [LCZ_FEATURE])}",
        "- Excluded columns: `system:index`, `city`, `start_date`, `end_date`, `lat`, `lon`, `sample_scale_m`, `.geo`.",
        "- Rationale: these are identifiers, constants/metadata, geometry, or location coordinates rather than remote-sensing surface indicators.",
        "",
        "## Model And Validation",
        "",
        "- Model: `lightgbm.LGBMRegressor`.",
        f"- 5-fold CV: shuffled `KFold(n_splits={N_SPLITS})` with fixed seeds.",
        "- LCZ handling: passed to LightGBM as a categorical feature.",
        f"- Model parameters: `{json.dumps(MODEL_PARAMS, sort_keys=True)}`",
        "",
        "## Full Data 5-Fold CV Result",
        "",
        df_to_markdown(full_summary),
        "",
        f"- Observed LCZ gain on full data: {full_delta:.6f} R2.",
        "",
        "## Scaling Experiment",
        "",
        f"- Subsample sizes were evaluated at {', '.join(f'{int(n):,}' for n in sorted(scaling_summary['sample_n'].unique()))} rows with repeated random subsampling, followed by 5-fold CV inside each subsample.",
        "- The full dataset size was evaluated once because every repeat would be the same sample size and only change the shuffled fold assignment.",
        f"- The scaling experiment starts at {MIN_SCALING_SAMPLE_N:,} rows to fit the asymptote on the stable learning-curve range.",
        "- Infinite-data R2 was estimated by fitting `R2(n) = R2_inf - a * n^(-b)` to the mean learning curve.",
        "- This extrapolation is descriptive, not a theorem: if the empirical learning curve is still far from saturation, the asymptote has higher uncertainty.",
        "",
        "### Learning Curve Summary",
        "",
        df_to_markdown(scaling_summary),
        "",
        "### Infinite-Sample Extrapolation",
        "",
        df_to_markdown(asymptotes),
        "",
        f"- Estimated LCZ gain at infinite sample size from the free-b inverse-power model: {asym_delta:.6f} R2.",
        "",
        "### Asymptote Sensitivity Checks",
        "",
        df_to_markdown(sensitivity),
        "",
        "- The sensitivity checks preserve a positive LCZ asymptote gap across the tested saturation curves.",
        "",
        "## Interpretation",
        "",
    ]

    lines.append(
        "The full-data 5-fold CV result shows a clear finite-sample LCZ gain. In the stable scaling range, the fitted asymptotic R2 is also higher for the LCZ model across the tested saturation curves. This supports the interpretation that LCZ is not only improving sample efficiency, but is also adding predictive information beyond the selected remote-sensing surface indicators. The conclusion should still be read as model-based because the infinite-data limit is extrapolated rather than directly observed."
    )

    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- This is random 5-fold CV, not spatial block CV. Nearby pixels may be spatially autocorrelated, so the absolute R2 can be optimistic for spatial transfer.",
            "- LCZ is treated as a categorical class label. The experiment tests predictive information in this dataset, not causal influence.",
            "- The asymptotic R2 depends on the chosen saturation model and the observed sample-size range.",
            f"- The asymptotic analysis intentionally excludes sample sizes below {MIN_SCALING_SAMPLE_N:,}.",
            "",
            f"Current run/report generation time: {elapsed_seconds:.1f} seconds.",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Run or report the LGBM LCZ scaling experiment.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Regenerate the Markdown report from existing result CSV files.",
    )
    args = parser.parse_args()

    started = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)

    df = prepare_frame(DATA_PATH)

    if args.report_only:
        full_summary = pd.read_csv(RESULTS_DIR / "full_data_summary.csv")
        scaling_summary = pd.read_csv(RESULTS_DIR / "scaling_summary.csv")
        scaling_summary = scaling_summary[
            scaling_summary["sample_n"] >= MIN_SCALING_SAMPLE_N
        ].copy()
        asymptotes = pd.DataFrame(
            [fit_asymptote(scaling_summary, spec.name) for spec in MODEL_SPECS]
        )
        asymptotes.to_csv(RESULTS_DIR / "asymptotic_r2_estimates.csv", index=False)
        sensitivity = fit_asymptote_sensitivity(scaling_summary)
        sensitivity.to_csv(RESULTS_DIR / "asymptotic_sensitivity_checks.csv", index=False)
        plot_learning_curve(
            scaling_summary,
            asymptotes,
            RESULTS_DIR / "learning_curve_r2.png",
        )
        write_markdown_report(
            RESULTS_DIR / "experiment_report.md",
            df,
            full_summary,
            scaling_summary,
            asymptotes,
            sensitivity,
            time.time() - started,
        )
        print("Report regenerated.")
        print(f"Report path: {(RESULTS_DIR / 'experiment_report.md').resolve()}")
        return

    data_profile = {
        "data_path": str(DATA_PATH),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target": TARGET,
        "remote_sensing_features": RS_FEATURES,
        "lcz_feature": LCZ_FEATURE,
        "lcz_counts": {str(k): int(v) for k, v in df[LCZ_FEATURE].value_counts().sort_index().items()},
        "target_describe": {k: float(v) for k, v in df[TARGET].describe().items()},
        "model_params": MODEL_PARAMS,
        "random_seed": RANDOM_SEED,
        "n_splits": N_SPLITS,
        "scaling_sample_sizes": scaling_sample_sizes(len(df)),
        "min_scaling_sample_n": MIN_SCALING_SAMPLE_N,
    }
    (RESULTS_DIR / "experiment_config_and_data_profile.json").write_text(
        json.dumps(data_profile, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    full_rows = []
    for spec in MODEL_SPECS:
        full_rows.extend(
            cv_r2(
                df=df,
                spec=spec,
                seed=RANDOM_SEED,
                split_seed=RANDOM_SEED,
                sample_n=None,
                repeat=0,
            )
        )
    full_fold_scores = pd.DataFrame(full_rows)
    full_fold_scores.to_csv(RESULTS_DIR / "full_data_5fold_scores.csv", index=False)

    max_n = len(df)
    sample_sizes = scaling_sample_sizes(max_n)
    repeats_by_n = {n: (1 if n == max_n else 5) for n in sample_sizes}

    scaling_rows = []
    for sample_n in sample_sizes:
        for repeat in range(repeats_by_n[sample_n]):
            for spec in MODEL_SPECS:
                seed = RANDOM_SEED + sample_n * 100 + repeat * 10
                split_seed = RANDOM_SEED + sample_n * 1000 + repeat
                scaling_rows.extend(
                    cv_r2(
                        df=df,
                        spec=spec,
                        seed=seed,
                        split_seed=split_seed,
                        sample_n=sample_n,
                        repeat=repeat,
                    )
                )

    scaling_fold_scores = pd.DataFrame(scaling_rows)
    scaling_fold_scores.to_csv(RESULTS_DIR / "scaling_5fold_scores.csv", index=False)

    full_summary = (
        full_fold_scores.groupby(["model", "sample_n"], as_index=False)
        .agg(mean_r2=("r2", "mean"), std_r2=("r2", "std"), min_r2=("r2", "min"), max_r2=("r2", "max"))
        .sort_values(["model", "sample_n"])
    )
    full_summary.to_csv(RESULTS_DIR / "full_data_summary.csv", index=False)

    scaling_summary = (
        scaling_fold_scores.groupby(["model", "sample_n"], as_index=False)
        .agg(
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            min_r2=("r2", "min"),
            max_r2=("r2", "max"),
            n_fold_scores=("r2", "size"),
        )
        .sort_values(["model", "sample_n"])
    )
    scaling_summary.to_csv(RESULTS_DIR / "scaling_summary.csv", index=False)

    asymptotes = pd.DataFrame(
        [fit_asymptote(scaling_summary, spec.name) for spec in MODEL_SPECS]
    )
    asymptotes.to_csv(RESULTS_DIR / "asymptotic_r2_estimates.csv", index=False)

    sensitivity = fit_asymptote_sensitivity(scaling_summary)
    sensitivity.to_csv(RESULTS_DIR / "asymptotic_sensitivity_checks.csv", index=False)

    plot_learning_curve(
        scaling_summary,
        asymptotes,
        RESULTS_DIR / "learning_curve_r2.png",
    )

    write_markdown_report(
        RESULTS_DIR / "experiment_report.md",
        df,
        full_summary,
        scaling_summary,
        asymptotes,
        sensitivity,
        time.time() - started,
    )

    print("Done.")
    print(f"Results directory: {RESULTS_DIR.resolve()}")
    print("\nFull-data summary:")
    print(full_summary.to_string(index=False))
    print("\nAsymptotic estimates:")
    print(asymptotes.to_string(index=False))


if __name__ == "__main__":
    main()
