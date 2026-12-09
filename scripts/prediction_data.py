#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AREA_BINS = [100, 150, 450, 800, 1500, np.inf]
AREA_LABELS = ["Very small", "Small", "Medium", "Large", "Very large"]

CASE_CITIES = [
    (864, "Norton Shores, United States"),
    (677, "Solna, Sweden"),
    (222, "Wenzhou, China"),
    (661, "Madrid, Spain"),
    (413, "Delhi, India"),
]

COLUMNS = [
    "method",
    "city_idx",
    "target_year",
    "target_month",
    "true_uhi",
    "predicted_uhi",
    "absolute_error",
    "squared_error",
]


def _finalize(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["method"] = method
    error = frame["predicted_uhi"] - frame["true_uhi"]
    frame["absolute_error"] = error.abs()
    frame["squared_error"] = error.pow(2)
    frame["city_idx"] = frame["city_idx"].astype(int)
    frame["target_year"] = frame["target_year"].astype(int)
    frame["target_month"] = frame["target_month"].astype(int)
    return frame[COLUMNS]


def load_city_results_dir(path: Path, method: str = "UHI-E3LLM") -> pd.DataFrame:
    files = sorted(path.glob("city_*_predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no city_*_predictions.csv below {path}")
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return _finalize(
        frame[["city_idx", "target_year", "target_month", "true_uhi", "predicted_uhi"]],
        method,
    )


def collect(output_root: Path) -> pd.DataFrame:
    path = output_root / "main_ensemble" / "ensemble" / "city_results"
    part = load_city_results_dir(path, "UHI-E3LLM")
    print(f"[ok] UHI-E3LLM: {len(part)} samples, {part['city_idx'].nunique()} cities")
    return part


def validate_collection(
    samples: pd.DataFrame,
    expected_cities: int = 100,
    expected_samples_per_city: int = 36,
    methods: list[str] | None = None,
) -> None:
    methods = methods or ["UHI-E3LLM"]
    key_columns = ["city_idx", "target_year", "target_month"]
    expected_samples = expected_cities * expected_samples_per_city
    period_bounds = {
        36: (2018, 2020),
        204: (2004, 2020),
    }
    expected_period = None
    if expected_samples_per_city in period_bounds:
        start_year, end_year = period_bounds[expected_samples_per_city]
        expected_period = {
            (year, month)
            for year in range(start_year, end_year + 1)
            for month in range(1, 13)
        }
    reference = None
    reference_method = methods[0]

    for method in methods:
        part = samples.loc[samples["method"] == method].copy()
        numeric_columns = [
            "true_uhi",
            "predicted_uhi",
            "absolute_error",
            "squared_error",
        ]
        finite = np.isfinite(part[numeric_columns].to_numpy(dtype=float))
        if not finite.all():
            bad_rows = part.loc[~finite.all(axis=1), key_columns].head().to_dict("records")
            raise ValueError(f"{method}: non-finite prediction or metric values at {bad_rows}")
        if len(part) != expected_samples:
            raise ValueError(
                f"{method}: expected {expected_samples} samples, found {len(part)}"
            )
        if part["city_idx"].nunique() != expected_cities:
            raise ValueError(
                f"{method}: expected {expected_cities} cities, "
                f"found {part['city_idx'].nunique()}"
            )
        counts = part.groupby("city_idx").size()
        if not counts.eq(expected_samples_per_city).all():
            bad = counts[counts.ne(expected_samples_per_city)].head().to_dict()
            raise ValueError(f"{method}: invalid per-city sample counts: {bad}")
        if part.duplicated(key_columns).any():
            raise ValueError(f"{method}: duplicate city/month prediction keys")
        observed_period = set(
            part[["target_year", "target_month"]].drop_duplicates().itertuples(
                index=False, name=None
            )
        )
        if expected_period is not None and observed_period != expected_period:
            start_year, end_year = period_bounds[expected_samples_per_city]
            raise ValueError(
                f"{method}: target period is not exactly "
                f"{start_year}-01 through {end_year}-12"
            )

        keyed = part[key_columns + ["true_uhi"]].sort_values(key_columns).reset_index(drop=True)
        if reference is None:
            reference = keyed
            continue
        if not keyed[key_columns].equals(reference[key_columns]):
            raise ValueError(f"{method}: prediction keys differ from {reference_method}")
        if not np.allclose(keyed["true_uhi"], reference["true_uhi"], atol=1e-6):
            raise ValueError(f"{method}: true labels differ from {reference_method}")


def city_metrics(samples: pd.DataFrame) -> pd.DataFrame:
    grouped = samples.groupby(["method", "city_idx"])
    frame = grouped.agg(
        samples=("true_uhi", "size"),
        mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
    ).reset_index()
    frame["rmse"] = np.sqrt(frame["mse"])
    return frame


def city_year_metrics(samples: pd.DataFrame) -> pd.DataFrame:
    grouped = samples.groupby(["method", "city_idx", "target_year"])
    frame = grouped.agg(
        samples=("true_uhi", "size"),
        mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
    ).reset_index()
    frame["rmse"] = np.sqrt(frame["mse"])
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to <output-root>/predictions_summary.",
    )
    parser.add_argument("--expected-cities", type=int, default=100)
    parser.add_argument("--expected-samples-per-city", type=int, default=36)
    args = parser.parse_args()

    out_dir = args.out_dir or args.output_root / "predictions_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect(args.output_root)
    validate_collection(
        samples,
        expected_cities=args.expected_cities,
        expected_samples_per_city=args.expected_samples_per_city,
        methods=["UHI-E3LLM"],
    )
    samples.to_csv(out_dir / "method_sample_errors.csv", index=False)
    city_metrics(samples).to_csv(out_dir / "method_city_metrics.csv", index=False)
    city_year_metrics(samples).to_csv(
        out_dir / "method_city_year_metrics.csv", index=False
    )
    print(f"Wrote validated UHI-E3LLM prediction summaries below {out_dir}")


if __name__ == "__main__":
    main()
