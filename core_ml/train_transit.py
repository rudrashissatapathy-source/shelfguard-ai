from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from app.router import PRODUCT_CATALOG

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "spoilage_model.joblib"

PRODUCT_CATEGORIES: List[str] = ["milk", "tomatoes", "leafy_greens", "bananas", "poultry"]

FEATURE_COLUMNS: List[str] = [
    "transit_hours",
    "storage_temp_c",
    "humidity_pct",
    "ac_failure_hours",
    "route_avg_temp_c",
    "route_avg_humidity_pct",
    "ideal_temp_c",
    "static_shelf_life_hours",
    "product_milk",
    "product_tomatoes",
    "product_leafy_greens",
    "product_bananas",
    "product_poultry",
]

# Calibrated Q10 biological spoilage acceleration factor (per 10°C rise above ideal_temp_c)
PRODUCT_Q10: Dict[str, float] = {
    "milk": 2.25,
    "tomatoes": 2.00,
    "leafy_greens": 2.35,
    "bananas": 2.10,
    "poultry": 2.45,
}


def simulate_q10_remaining_hours(
    product_type: str,
    transit_hours: float,
    storage_temp_c: float,
    humidity_pct: float,
    ac_failure_hours: float,
    route_avg_temp_c: float,
    route_avg_humidity_pct: float,
) -> float:
    """Compute physics-calibrated remaining shelf life (hours) via Q10 thermal decay kinetics."""
    spec = PRODUCT_CATALOG[product_type]
    q10 = PRODUCT_Q10[product_type]

    effective_ac_fail = min(max(ac_failure_hours, 0.0), max(transit_hours, 0.0))
    normal_hours = max(transit_hours - effective_ac_fail, 0.0)

    # Minor thermal leakage through trailer walls when ambient exceeds storage setpoint
    ambient_leakage = 0.035 * max(0.0, route_avg_temp_c - storage_temp_c)
    normal_temp_c = storage_temp_c + ambient_leakage

    # During AC breakdown, cargo chamber warms asymptotically toward route ambient temperature
    warm_fraction = min(0.92, 0.48 + 0.075 * effective_ac_fail)
    failure_temp_c = max(
        storage_temp_c,
        storage_temp_c + warm_fraction * max(0.0, route_avg_temp_c - storage_temp_c),
    )

    normal_rate = q10 ** ((normal_temp_c - spec.ideal_temp_c) / 10.0)
    failure_rate = q10 ** ((failure_temp_c - spec.ideal_temp_c) / 10.0)

    # Moisture & condensation penalty above 78% relative humidity
    effective_humidity = (
        normal_hours * humidity_pct
        + effective_ac_fail * max(humidity_pct, route_avg_humidity_pct)
    ) / max(transit_hours, 1e-6)
    humidity_multiplier = 1.0 + max(0.0, effective_humidity - 78.0) * 0.009

    equivalent_hours_consumed = (
        normal_hours * normal_rate + effective_ac_fail * failure_rate
    ) * humidity_multiplier

    remaining = max(0.0, spec.static_shelf_life_hours - equivalent_hours_consumed)
    return float(remaining)


def generate_synthetic_dataset(
    n_samples: int = 25000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate physics-calibrated transit spoilage samples across all ProductType categories."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    targets: List[float] = []

    samples_per_product = max(1, n_samples // len(PRODUCT_CATEGORIES))

    for product_type in PRODUCT_CATEGORIES:
        spec = PRODUCT_CATALOG[product_type]
        for i in range(samples_per_product):
            # Cover short urban hops and long interstate hauls
            if i % 3 == 0:
                transit_hours = float(rng.uniform(1.0, 14.0))
            else:
                transit_hours = float(rng.uniform(1.0, 48.0))

            # Mix realistic near-setpoint runs and abusive warm-storage runs
            if i % 2 == 0:
                storage_temp_c = float(
                    np.clip(spec.ideal_temp_c + rng.normal(2.0, 4.5), 0.0, 35.0)
                )
            else:
                storage_temp_c = float(rng.uniform(0.0, 35.0))

            humidity_pct = float(rng.uniform(35.0, 100.0))
            route_avg_temp_c = float(rng.uniform(18.0, 44.0))
            route_avg_humidity_pct = float(rng.uniform(30.0, 98.0))

            # Ensure dense coverage of zero-failure and partial/full AC breakdown scenarios
            if rng.random() < 0.35:
                ac_failure_hours = 0.0
            else:
                ac_failure_hours = float(rng.uniform(0.25, transit_hours))

            clean_remaining = simulate_q10_remaining_hours(
                product_type=product_type,
                transit_hours=transit_hours,
                storage_temp_c=storage_temp_c,
                humidity_pct=humidity_pct,
                ac_failure_hours=ac_failure_hours,
                route_avg_temp_c=route_avg_temp_c,
                route_avg_humidity_pct=route_avg_humidity_pct,
            )
            # Add small sensor/biological variance while keeping physical bounds
            noisy_remaining = float(
                np.clip(
                    clean_remaining + rng.normal(0.0, 0.25),
                    0.0,
                    spec.static_shelf_life_hours,
                )
            )

            row: Dict[str, float] = {
                "transit_hours": transit_hours,
                "storage_temp_c": storage_temp_c,
                "humidity_pct": humidity_pct,
                "ac_failure_hours": ac_failure_hours,
                "route_avg_temp_c": route_avg_temp_c,
                "route_avg_humidity_pct": route_avg_humidity_pct,
                "ideal_temp_c": spec.ideal_temp_c,
                "static_shelf_life_hours": spec.static_shelf_life_hours,
            }
            for cat in PRODUCT_CATEGORIES:
                row[f"product_{cat}"] = 1.0 if cat == product_type else 0.0

            rows.append(row)
            targets.append(noisy_remaining)

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    y = np.asarray(targets, dtype=np.float32)
    return df, y


def train_and_save_model(
    output_path: Path = DEFAULT_MODEL_PATH,
    n_samples: int = 25000,
    seed: int = 42,
) -> Dict[str, float]:
    """Train XGBRegressor on Q10 synthetic data and save joblib artifact."""
    X, y = generate_synthetic_dataset(n_samples=n_samples, seed=seed)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=seed
    )

    model = XGBRegressor(
        n_estimators=700,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.95,
        colsample_bytree=1.0,
        reg_alpha=0.05,
        reg_lambda=0.5,
        min_child_weight=2,
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    preds = np.clip(model.predict(X_val), 0.0, None)
    rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
    mae = float(mean_absolute_error(y_val, preds))
    r2 = float(r2_score(y_val, preds))

    metrics = {
        "rmse_hours": round(rmse, 4),
        "mae_hours": round(mae, 4),
        "r2": round(r2, 5),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "product_categories": PRODUCT_CATEGORIES,
        "product_q10": PRODUCT_Q10,
        "metrics": metrics,
        "model_version": "1.0.0",
    }
    joblib.dump(artifact, output_path)
    return metrics


def main() -> None:
    metrics = train_and_save_model()
    print(f"Saved transit spoilage model to {DEFAULT_MODEL_PATH}")
    print(f"Validation metrics: {metrics}")


if __name__ == "__main__":
    main()
