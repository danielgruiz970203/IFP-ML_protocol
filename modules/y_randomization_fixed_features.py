#!/usr/bin/env python3
"""
Y-randomization for tuned QSAR models reconstructed with fixed features.

This script is designed for the tuning_summary.csv files produced by the
project pipeline. It:

1. reads finalist rows from tuning_summary.csv;
2. loads the original full train_file;
3. restricts the data to train_elements (the original test set is ignored);
4. reconstructs the fixed-feature regressor from best_params;
5. computes an observed repeated outer-CV metric with the real y;
6. permutes y and repeats exactly the same CV procedure;
7. reports an empirical one-sided p-value and the null distribution.

Important scope
---------------
This is the fixed-features version. It does not re-run feature selection or
hyperparameter tuning for every permutation. Therefore, it tests whether the
already-defined fixed-feature/fixed-hyperparameter model retains predictive
signal under y permutation. It should be reported with that qualification.

The independent test set is never used in fitting, CV, permutation, or model
selection.
"""

from __future__ import print_function

import argparse
import ast
import csv
import json
import math
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover - fallback for minimal environments
    spearmanr = None

try:
    from joblib import Parallel, delayed
except Exception:  # pragma: no cover
    Parallel = None
    delayed = None


SUPPORTED_REGRESSORS = {
    "ElasticNet",
    "ExtraTrees",
    "GaussianProcess",
    "GradientBoosting",
    "HistGradientBoosting",
    "KNeighbors",
    "Lasso",
    "LinearSVR",
    "RandomForest",
    "Ridge",
    "SVR_RBF",
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Y-randomization for tuning_summary models with fixed features."
    )
    p.add_argument(
        "--tuning-summary",
        required=True,
        action="append",
        help="Path to tuning_summary.csv. Repeat for multiple files, normally one base per run.",
    )
    p.add_argument(
        "--ranks",
        "--rank",
        dest="ranks",
        default=None,
        help="Comma-separated tuned_rank values to test, e.g. 1,2,5. --rank is accepted as an alias. Default: all rows.",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Use the first N rows after sorting by tuned_rank. Ignored when --ranks is supplied.",
    )
    p.add_argument(
        "--target-column",
        default=None,
        help="Target column. If omitted, use target_column from the CSV when present, otherwise pKi_value.",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Directory for summary and null-distribution CSV files.",
    )
    p.add_argument(
        "--n-permutations",
        type=int,
        default=1000,
        help="Number of y permutations per model (default: 1000).",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Number of repeated outer-CV rounds (default: 20).",
    )
    p.add_argument(
        "--outer-folds",
        type=int,
        default=5,
        help="Number of outer folds (default: 5).",
    )
    p.add_argument(
        "--random-state",
        type=int,
        default=12345,
        help="Seed used to create fixed repeated CV splits and permutation seeds.",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel permutations per model. Use 1 on machines with limited RAM.",
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="Optional root used when a path stored in the CSV is not available locally.",
    )
    p.add_argument(
        "--feature-frequency-min",
        type=float,
        default=40.0,
        help="Minimum incvfeature(%%) used when features_file is a pp_summary_cv.csv (default: 40).",
    )
    p.add_argument(
        "--no-scaling",
        action="store_true",
        help="Do not use StandardScaler before the regressor. Default matches the project pipeline assumption.",
    )
    p.add_argument(
        "--metric",
        choices=["r2", "rmse", "mae", "spearman"],
        default="r2",
        help="Metric used for the empirical one-sided p-value (default: r2).",
    )
    return p.parse_args()


def clean_path(value, data_root=None):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    path = os.path.expanduser(str(value).strip())
    if os.path.exists(path):
        return path
    if data_root:
        # Preserve the basename when the original absolute path belongs to a
        # different machine. This is intentionally conservative.
        candidate = os.path.join(data_root, os.path.basename(path))
        if os.path.exists(candidate):
            return candidate
    return path


def parse_literal(value, field_name):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Campo vazio: {}".format(field_name))
    text = str(value).strip()
    try:
        return ast.literal_eval(text)
    except Exception as exc:
        raise ValueError("Não foi possível interpretar {}: {}".format(field_name, exc))


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(path)
    if ext in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    # Some project files use a tab separator even though their extension is
    # .csv. Automatic detection keeps the loader compatible with both forms.
    return pd.read_csv(path, sep=None, engine="python")


def parse_frequency(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().replace("%", "")
    try:
        return float(text)
    except Exception:
        return None


def normalize_feature_name(name):
    name = str(name).strip()
    if name.startswith("incvfeature(%)|"):
        return name.split("|", 1)[1]
    if name.startswith("outcvfeature(%)|"):
        return name.split("|", 1)[1]
    return name


def extract_features_from_summary(path, regressor, min_frequency):
    table = load_table(path)
    if "Regressor" in table.columns:
        matching = table[table["Regressor"].astype(str) == str(regressor)]
        row = matching.iloc[0] if len(matching) else table.iloc[0]
    else:
        row = table.iloc[0]

    feature_columns = [
        c for c in table.columns if str(c).startswith("incvfeature(%)|")
    ]
    if not feature_columns:
        feature_columns = [
            c for c in table.columns if str(c).startswith("outcvfeature(%)|")
        ]
    if not feature_columns:
        raise ValueError(
            "Nenhuma coluna incvfeature(%)|<feature> foi encontrada em {}".format(path)
        )

    features = []
    for col in feature_columns:
        frequency = parse_frequency(row[col])
        if frequency is not None and frequency >= float(min_frequency):
            features.append(normalize_feature_name(col))
    if not features:
        raise ValueError(
            "Nenhuma feature atingiu --feature-frequency-min={} em {} para {}".format(
                min_frequency, path, regressor
            )
        )
    return features


def extract_features(path, regressor, min_frequency):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv", ".tab"):
        # The project uses pp_summary_cv.csv as features_file. Detect that
        # format first; otherwise accept a simple one-feature-per-row file.
        table = load_table(path)
        if any(str(c).startswith("incvfeature(%)|") for c in table.columns):
            return extract_features_from_summary(path, regressor, min_frequency)
        values = table.iloc[:, 0].tolist()
        return [str(v).strip() for v in values if str(v).strip()]
    if ext == ".json":
        with open(path, "r") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            for key in ("features", "selected_features", "feature_names"):
                if key in payload:
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError("JSON de features deve conter uma lista.")
        return [str(v) for v in payload]
    with open(path, "r") as handle:
        return [line.strip() for line in handle if line.strip()]


def resolve_features_in_dataframe(features, dataframe):
    columns = list(dataframe.columns)
    resolved = []
    missing = []
    for feature in features:
        if feature in dataframe.columns:
            resolved.append(feature)
            continue
        # Support numeric indices saved as text.
        try:
            index = int(feature)
            if 0 <= index < len(columns):
                resolved.append(columns[index])
                continue
        except Exception:
            pass
        missing.append(feature)
    if missing:
        raise KeyError(
            "Features não encontradas no train_file: {}".format(", ".join(map(str, missing[:20])))
        )
    return resolved


def parse_best_params(value):
    if isinstance(value, dict):
        payload = value
    else:
        text = str(value).strip()
        try:
            payload = json.loads(text)
        except Exception:
            payload = ast.literal_eval(text)
    cleaned = {}
    for key, val in payload.items():
        key = str(key)
        if key.startswith("regressor__"):
            key = key[len("regressor__"):]
        elif "__" in key:
            key = key.split("__", 1)[1]
        cleaned[key] = val
    return cleaned


def set_if_missing(params, key, value):
    if key not in params:
        params[key] = value


def build_regressor(name, params, random_state, n_jobs):
    params = dict(params)
    if name == "Ridge":
        return Ridge(**params)
    if name == "ElasticNet":
        set_if_missing(params, "random_state", random_state)
        return ElasticNet(**params)
    if name == "Lasso":
        set_if_missing(params, "random_state", random_state)
        return Lasso(**params)
    if name == "LinearSVR":
        set_if_missing(params, "random_state", random_state)
        return LinearSVR(**params)
    if name == "SVR_RBF":
        params.pop("kernel", None)
        return SVR(kernel="rbf", **params)
    if name == "RandomForest":
        set_if_missing(params, "random_state", random_state)
        set_if_missing(params, "n_jobs", n_jobs)
        return RandomForestRegressor(**params)
    if name == "ExtraTrees":
        set_if_missing(params, "random_state", random_state)
        set_if_missing(params, "n_jobs", n_jobs)
        return ExtraTreesRegressor(**params)
    if name == "GradientBoosting":
        set_if_missing(params, "random_state", random_state)
        return GradientBoostingRegressor(**params)
    if name == "HistGradientBoosting":
        set_if_missing(params, "random_state", random_state)
        return HistGradientBoostingRegressor(**params)
    if name == "KNeighbors":
        return KNeighborsRegressor(**params)
    if name == "GaussianProcess":
        # The original summary normally stores only regressor parameters. Use
        # a deterministic, smooth default kernel when no kernel was serialized.
        params.pop("kernel", None)
        set_if_missing(params, "normalize_y", True)
        set_if_missing(
            params,
            "kernel",
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(1.0, (1e-3, 1e3))
            + WhiteKernel(1e-5, (1e-8, 1e0)),
        )
        return GaussianProcessRegressor(**params)
    raise ValueError(
        "Regressor não suportado: {}. Suportados: {}".format(
            name, ", ".join(sorted(SUPPORTED_REGRESSORS))
        )
    )


def build_pipeline(regressor_name, best_params, random_state, n_jobs, scaling=True):
    estimator = build_regressor(regressor_name, best_params, random_state, n_jobs)
    steps = []
    if scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("regressor", estimator))
    return Pipeline(steps)


def safe_spearman(y_true, y_pred):
    if spearmanr is not None:
        result = spearmanr(y_true, y_pred)
        # SciPy versions differ: newer versions expose .statistic, while
        # older versions expose .correlation. The tuple fallback supports
        # both legacy and current return types.
        value = getattr(result, "statistic", None)
        if value is None:
            value = getattr(result, "correlation", None)
        if value is None:
            value = result[0]
        return float(value) if np.isfinite(value) else 0.0
    return float(pd.Series(y_true).rank().corr(pd.Series(y_pred).rank()))


def calculate_metrics(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": safe_spearman(y_true, y_pred),
    }


def make_fixed_splits(n_samples, repeats, folds, random_state):
    all_splits = []
    rng = np.random.RandomState(random_state)
    for repeat in range(int(repeats)):
        seed = int(rng.randint(0, 2**31 - 1))
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        all_splits.extend((repeat, train_idx, valid_idx) for train_idx, valid_idx in splitter.split(np.arange(n_samples)))
    return all_splits


def repeated_cv_metrics(X, y, pipeline, splits):
    y_true_all = []
    y_pred_all = []
    for _, train_idx, valid_idx in splits:
        model = clone(pipeline)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[valid_idx])
        y_true_all.extend(y[valid_idx].tolist())
        y_pred_all.extend(np.asarray(pred, dtype=float).tolist())
    return calculate_metrics(np.asarray(y_true_all), np.asarray(y_pred_all))


def permuted_metrics(X, y, pipeline, splits, permutation_seed):
    rng = np.random.RandomState(permutation_seed)
    y_perm = np.asarray(y, dtype=float).copy()
    rng.shuffle(y_perm)
    return repeated_cv_metrics(X, y_perm, pipeline, splits)


def empirical_pvalue(observed, null_values, metric):
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[np.isfinite(null_values)]
    if metric in ("r2", "spearman"):
        count = int(np.sum(null_values >= observed))
    else:
        count = int(np.sum(null_values <= observed))
    return float((count + 1.0) / (len(null_values) + 1.0))


def select_rows(summary_paths, ranks=None, top_n=None):
    frames = []
    for path in summary_paths:
        frame = pd.read_csv(path)
        frame["_summary_path"] = os.path.abspath(path)
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table["tuned_rank_num"] = pd.to_numeric(table["tuned_rank"], errors="coerce")
    table = table.sort_values(["_summary_path", "tuned_rank_num"])
    if ranks is not None:
        table = table[table["tuned_rank_num"].isin(ranks)]
    elif top_n is not None:
        table = table.groupby("_summary_path", group_keys=False).head(int(top_n))
    if table.empty:
        raise ValueError("Nenhuma linha foi selecionada em tuning_summary.")
    return table


def choose_target_column(row, explicit):
    if explicit:
        return explicit
    if "target_column" in row.index and str(row["target_column"]).strip() not in ("", "nan"):
        return str(row["target_column"]).strip()
    return "pKi_value"


def load_model_data(row, target_column, data_root, min_frequency):
    train_path = clean_path(row.get("train_file"), data_root)
    feature_path = clean_path(row.get("features_file"), data_root)
    if not train_path or not os.path.exists(train_path):
        raise FileNotFoundError("train_file não encontrado: {}".format(train_path))
    if not feature_path or not os.path.exists(feature_path):
        raise FileNotFoundError("features_file não encontrado: {}".format(feature_path))

    data = load_table(train_path)
    if target_column not in data.columns:
        raise KeyError("Target '{}' não está em {}".format(target_column, train_path))
    raw_features = extract_features(feature_path, row["Regressor"], min_frequency)
    features = resolve_features_in_dataframe(raw_features, data)
    train_elements = parse_literal(row.get("train_elements"), "train_elements")
    train_elements = [int(i) for i in train_elements]
    if min(train_elements) < 0 or max(train_elements) >= len(data):
        raise IndexError("train_elements contém índices fora de {}".format(train_path))
    subset = data.iloc[train_elements].copy()
    X = subset[features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    y = pd.to_numeric(subset[target_column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Dados não finitos encontrados em {}".format(train_path))
    return X, y, features, train_path, feature_path


def run_one_model(row, args, splits_cache):
    model_key = str(row["model_key"])
    regressor = str(row["Regressor"])
    target_column = choose_target_column(row, args.target_column)
    X, y, features, train_path, feature_path = load_model_data(
        row, target_column, args.data_root, args.feature_frequency_min
    )
    splits = splits_cache.setdefault(
        (len(y), args.repeats, args.outer_folds),
        make_fixed_splits(len(y), args.repeats, args.outer_folds, args.random_state),
    )
    params = parse_best_params(row["best_params"])
    pipeline = build_pipeline(
        regressor,
        params,
        args.random_state,
        1 if args.n_jobs != 1 else args.n_jobs,
        scaling=not args.no_scaling,
    )
    observed = repeated_cv_metrics(X, y, pipeline, splits)

    seeds = [args.random_state + 1000003 * (i + 1) for i in range(args.n_permutations)]
    if args.n_jobs != 1 and Parallel is not None:
        null_metrics = Parallel(n_jobs=args.n_jobs, prefer="processes")(
            delayed(permuted_metrics)(X, y, pipeline, splits, seed) for seed in seeds
        )
    else:
        null_metrics = [permuted_metrics(X, y, pipeline, splits, seed) for seed in seeds]

    null_frame = pd.DataFrame(null_metrics)
    p_value = empirical_pvalue(observed[args.metric], null_frame[args.metric].to_numpy(), args.metric)
    null_mean = float(null_frame[args.metric].mean())
    null_sd = float(null_frame[args.metric].std(ddof=1)) if len(null_frame) > 1 else float("nan")
    z_score = float((observed[args.metric] - null_mean) / null_sd) if null_sd > 0 else float("nan")
    percentile = float(np.mean(null_frame[args.metric].to_numpy() <= observed[args.metric]))
    passed = bool(p_value < 0.05 and ((args.metric in ("r2", "spearman") and observed[args.metric] > null_mean) or (args.metric in ("rmse", "mae") and observed[args.metric] < null_mean)))

    summary = {
        "summary_file": row["_summary_path"],
        "tuned_rank": int(row["tuned_rank_num"]),
        "model_key": model_key,
        "Regressor": regressor,
        "target_column": target_column,
        "n_train": int(len(y)),
        "n_features_fixed_loaded": int(len(features)),
        "repeats": int(args.repeats),
        "outer_folds": int(args.outer_folds),
        "n_permutations": int(args.n_permutations),
        "metric_for_test": args.metric,
        "observed_fixed_cv_r2": observed["r2"],
        "observed_fixed_cv_rmse": observed["rmse"],
        "observed_fixed_cv_mae": observed["mae"],
        "observed_fixed_cv_spearman": observed["spearman"],
        "null_mean_metric": null_mean,
        "null_sd_metric": null_sd,
        "empirical_p_value": p_value,
        "observed_null_z": z_score,
        "observed_percentile_in_null": percentile,
        "y_randomization_pass_p_lt_0.05": passed,
        "reference_tuned_outer_Q2": float(row["tuned_outer_Q2"]),
        "reference_test_R2": float(row["test_R2"]) if "test_R2" in row.index else float("nan"),
        "train_file": train_path,
        "features_file": feature_path,
    }
    null_frame.insert(0, "permutation", np.arange(1, len(null_frame) + 1))
    null_frame.insert(0, "model_key", model_key)
    null_frame.insert(0, "tuned_rank", int(row["tuned_rank_num"]))
    return summary, null_frame


def main():
    args = parse_args()
    if args.n_permutations < 100:
        raise ValueError("Use pelo menos 100 permutações; 1000 é recomendado para o resultado final.")
    if args.repeats < 1 or args.outer_folds < 2:
        raise ValueError("--repeats deve ser >=1 e --outer-folds deve ser >=2.")
    os.makedirs(args.output_dir, exist_ok=True)
    ranks = None
    if args.ranks:
        ranks = set(int(v.strip()) for v in args.ranks.split(",") if v.strip())
    table = select_rows(args.tuning_summary, ranks=ranks, top_n=args.top_n)
    splits_cache = {}
    summaries = []
    null_frames = []
    total = len(table)
    for index, (_, row) in enumerate(table.iterrows(), start=1):
        print("[{}/{}] {}".format(index, total, row["model_key"]), flush=True)
        summary, null_frame = run_one_model(row, args, splits_cache)
        summaries.append(summary)
        null_frames.append(null_frame)
    summary_path = os.path.join(args.output_dir, "y_randomization_summary.csv")
    null_path = os.path.join(args.output_dir, "y_randomization_null_distributions.csv")
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    pd.concat(null_frames, ignore_index=True).to_csv(null_path, index=False)
    print("Resumo salvo em: {}".format(summary_path))
    print("Distribuições nulas salvas em: {}".format(null_path))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERRO: {}".format(exc), file=sys.stderr)
        sys.exit(1)
