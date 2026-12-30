#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robustness_validation.py

Validação de robustez de modelos finais com features fixas.

Módulos:
  1) Repeated CV / Repeated Nested CV
  2) Resíduos OOF por molécula
  3) Estabilidade de ranking
  4) Y-randomization

O test externo NÃO participa da seleção/tuning. Se as colunas test_y_real e
test_y_pred estiverem presentes no tuning_summary, o script apenas gera um
diagnóstico residual adicional do test.

Compatível com Python 3.7+.

Exemplo:
python robustness_validation.py \
    --tuning-summary tuning_summary.csv \
    --tune-script tune_fixed_features_test_elements_predictions.py \
    --output-dir robustness_results \
    --ranks 1,2,3 \
    --outer-folds 5 \
    --repeats 20 \
    --inner-folds 5 \
    --n-iter 60 \
    --n-jobs 6 \
    --y-randomizations 100
"""

from __future__ import print_function

import argparse
import ast
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tuning-summary", required=True, type=Path)
    p.add_argument("--tune-script", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--ranks", default=None, help="Ex.: 1,2,3. Default: todos.")
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--inner-folds", type=int, default=5)
    p.add_argument("--n-iter", type=int, default=60)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--cv-mode",
        choices=["nested", "fixed_params"],
        default="nested",
        help=(
            "nested: retuna dentro de cada outer fold; "
            "fixed_params: usa best_params do tuning_summary."
        ),
    )
    p.add_argument("--extreme-quantile", type=float, default=0.20)
    p.add_argument(
        "--ranking-fractions",
        default="0.10,0.20,0.25",
        help="Frações Top-N para estabilidade de ranking.",
    )
    p.add_argument("--y-randomizations", type=int, default=100)
    p.add_argument(
        "--yrand-mode",
        choices=["fixed_params", "retune"],
        default="fixed_params",
        help=(
            "fixed_params é muito mais barato; retune repete o tuning em cada "
            "permutação e é mais rigoroso, porém muito mais caro."
        ),
    )
    p.add_argument(
        "--yrand-folds",
        type=int,
        default=5,
        help="Folds usados em cada permutação de Y.",
    )
    p.add_argument("--skip-y-randomization", action="store_true")
    return p.parse_args(argv)


def load_helper(path):
    path = Path(path).resolve()
    module_name = "tune_helper_for_robustness"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Não foi possível importar {}".format(path))
    module = importlib.util.module_from_spec(spec)
    # Necessário para dataclasses no Python 3.7.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def parse_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        out = json.loads(text)
    except Exception:
        out = ast.literal_eval(text)
    return list(out)


def resolve_existing_path(raw, summary_dir):
    raw = str(raw).strip()
    p = Path(raw).expanduser()
    candidates = [p, summary_dir / p, summary_dir.parent / p]
    if not p.is_absolute():
        parts = p.parts
        if parts and parts[0] == summary_dir.name:
            candidates.append(summary_dir.joinpath(*parts[1:]))
        if "models" in parts:
            idx = parts.index("models")
            candidates.append(summary_dir.joinpath(*parts[idx:]))
    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate.resolve()
        except OSError:
            pass
    raise FileNotFoundError(
        "Arquivo não encontrado: {}\nTentativas:\n{}".format(
            raw, "\n".join("  - {}".format(x) for x in candidates)
        )
    )


def slugify(text):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(text))


def load_model_payload(row, summary_dir):
    model_path = resolve_existing_path(row["model_path"], summary_dir)
    payload = joblib.load(str(model_path))
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("Joblib sem lista 'features': {}".format(model_path))
    return model_path, payload, [str(x) for x in features]


def reconstruct_train(row, helper, summary_dir):
    train_path = resolve_existing_path(row["train_file"], summary_dir)
    frame = helper.load_dataset(train_path)
    elements = parse_list(row.get("train_elements"))
    if not elements:
        raise ValueError(
            "train_elements ausente. Gere o tuning_summary com --evaluate-test."
        )
    missing = [idx for idx in elements if idx not in frame.index]
    if missing:
        raise ValueError(
            "train_elements inexistentes em {}: {}".format(train_path, missing[:10])
        )

    model_path, payload, features = load_model_payload(row, summary_dir)
    target = payload.get("target_column", None)
    if not target:
        # Compatibilidade com versões antigas.
        for candidate in ["pEC50_value", "pKi_value"]:
            if candidate in frame.columns:
                target = candidate
                break
    if not target or target not in frame.columns:
        raise ValueError("Não foi possível resolver a coluna target.")

    train_frame = frame.loc[elements].copy()
    X, y = helper.prepare_xy(train_frame, features, target, str(train_path))

    return {
        "train_path": train_path,
        "model_path": model_path,
        "payload": payload,
        "features": features,
        "target": target,
        "frame": train_frame,
        "elements": elements,
        "X": X,
        "y": y.reset_index(drop=True),
    }


def safe_spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    res = spearmanr(a[mask], b[mask])
    val = res.statistic if hasattr(res, "statistic") else res[0]
    return float(val) if np.isfinite(val) else np.nan


def metrics(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": safe_spearman(y_true, y_pred),
    }


def apply_best_params(pipeline, row):
    params = {}
    raw = row.get("best_params", "")
    if raw is not None and str(raw).strip():
        try:
            params = json.loads(str(raw))
        except Exception:
            params = ast.literal_eval(str(raw))
    params = {k: v for k, v in params.items() if v is not None}
    if params:
        pipeline.set_params(**params)
    return pipeline


def fit_outer_model(row, helper, X_fit, y_fit, inner_folds, n_iter,
                    seed, n_jobs, mode):
    pipeline, space = helper.make_pipeline(row["Regressor"], seed)
    if mode == "fixed_params":
        estimator = apply_best_params(pipeline, row)
        estimator.fit(X_fit, y_fit)
        return estimator, np.nan, {}

    inner_splits = helper.make_cv_indices(y_fit, inner_folds, seed + 17)
    search = helper.make_search(
        pipeline=pipeline,
        space=space,
        inner_splits=inner_splits,
        n_iter=n_iter,
        random_state=seed,
        n_jobs=n_jobs,
    )
    search.fit(X_fit, y_fit)
    return search.best_estimator_, float(search.best_score_), search.best_params_


def mean_pairwise_jaccard(sets):
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = set(sets[i]), set(sets[j])
            u = a | b
            vals.append(len(a & b) / float(len(u)) if u else 1.0)
    return float(np.mean(vals)) if vals else np.nan


def run_repeated_cv(row, helper, data, args, model_dir):
    X = data["X"].reset_index(drop=True)
    y = data["y"].reset_index(drop=True)
    elements = list(data["elements"])

    pred_rows = []
    fold_rows = []

    for repeat_id in range(1, args.repeats + 1):
        seed = args.random_state + (repeat_id - 1) * 1009
        outer = helper.make_cv_indices(y, args.outer_folds, seed)

        for fold_id, (fit_idx, valid_idx) in enumerate(outer, start=1):
            est, inner_best, best_params = fit_outer_model(
                row=row,
                helper=helper,
                X_fit=X.iloc[fit_idx],
                y_fit=y.iloc[fit_idx],
                inner_folds=args.inner_folds,
                n_iter=args.n_iter,
                seed=seed + fold_id * 31,
                n_jobs=args.n_jobs,
                mode=args.cv_mode,
            )
            yp = np.asarray(est.predict(X.iloc[valid_idx]), dtype=float)
            yt = y.iloc[valid_idx].to_numpy(dtype=float)
            m = metrics(yt, yp)

            fold_rows.append({
                "tuned_rank": int(row["tuned_rank"]),
                "model_key": row["model_key"],
                "repeat": repeat_id,
                "outer_fold": fold_id,
                "seed": seed,
                "n_fit": len(fit_idx),
                "n_valid": len(valid_idx),
                "outer_r2": m["r2"],
                "outer_rmse": m["rmse"],
                "outer_mae": m["mae"],
                "outer_spearman": m["spearman"],
                "inner_best_r2": inner_best,
                "best_params": json.dumps(best_params, sort_keys=True, default=str),
            })

            for local_i, pos in enumerate(valid_idx):
                err = float(yp[local_i] - yt[local_i])
                pred_rows.append({
                    "tuned_rank": int(row["tuned_rank"]),
                    "model_key": row["model_key"],
                    "repeat": repeat_id,
                    "outer_fold": fold_id,
                    "train_position": int(pos),
                    "element": elements[int(pos)],
                    "y_real": float(yt[local_i]),
                    "y_pred_oof": float(yp[local_i]),
                    "signed_error": err,
                    "abs_error": abs(err),
                    "squared_error": err * err,
                })

    pred_df = pd.DataFrame(pred_rows)
    fold_df = pd.DataFrame(fold_rows)

    expected = args.repeats
    counts = pred_df.groupby("element").size()
    if not (counts == expected).all():
        raise RuntimeError(
            "Cada molécula deveria ter {} previsões OOF; observado: {}".format(
                expected, counts.value_counts().to_dict()
            )
        )

    molecule_df = (
        pred_df.groupby(["element", "train_position", "y_real"], as_index=False)
        .agg(
            mean_y_pred_OOF=("y_pred_oof", "mean"),
            sd_y_pred_OOF=("y_pred_oof", "std"),
            median_y_pred_OOF=("y_pred_oof", "median"),
            mean_abs_error_OOF=("abs_error", "mean"),
            mean_squared_error_OOF=("squared_error", "mean"),
            n_oof_predictions=("y_pred_oof", "size"),
        )
    )
    molecule_df["abs_error_mean_prediction"] = np.abs(
        molecule_df["y_real"] - molecule_df["mean_y_pred_OOF"]
    )
    molecule_df["signed_error_mean_prediction"] = (
        molecule_df["mean_y_pred_OOF"] - molecule_df["y_real"]
    )

    mean_y = float(y.mean())
    qlo = float(y.quantile(args.extreme_quantile))
    qhi = float(y.quantile(1.0 - args.extreme_quantile))

    def group(v):
        if v <= qlo:
            return "low"
        if v >= qhi:
            return "high"
        return "middle"

    molecule_df["activity_group"] = molecule_df["y_real"].map(group)
    molecule_df["toward_mean"] = (
        ((molecule_df["y_real"] < mean_y) &
         (molecule_df["mean_y_pred_OOF"] > molecule_df["y_real"])) |
        ((molecule_df["y_real"] > mean_y) &
         (molecule_df["mean_y_pred_OOF"] < molecule_df["y_real"]))
    )
    molecule_df["shrinkage_to_mean"] = (
        np.abs(molecule_df["y_real"] - mean_y)
        - np.abs(molecule_df["mean_y_pred_OOF"] - mean_y)
    )

    pred_df.to_csv(model_dir / "oof_predictions_long.csv", index=False)
    fold_df.to_csv(model_dir / "outer_fold_metrics.csv", index=False)
    molecule_df.sort_values(
        "abs_error_mean_prediction", ascending=False
    ).to_csv(model_dir / "residuals_per_molecule.csv", index=False)
    molecule_df[
        molecule_df["activity_group"].isin(["low", "high"])
    ].sort_values("y_real").to_csv(model_dir / "extreme_molecules.csv", index=False)

    return pred_df, fold_df, molecule_df


def ranking_analysis(pred_df, fractions, model_dir):
    repeats = sorted(pred_df["repeat"].unique())
    per_repeat = []
    top_sets = {f: [] for f in fractions}
    molecule_records = []

    for rep in repeats:
        d = pred_df[pred_df["repeat"] == rep].copy()
        # Há exatamente uma previsão OOF por molécula/repeat.
        d["true_rank"] = d["y_real"].rank(method="average", ascending=False)
        d["pred_rank"] = d["y_pred_oof"].rank(method="average", ascending=False)
        rho = safe_spearman(d["y_real"], d["y_pred_oof"])
        rec = {"repeat": int(rep), "spearman_rank": rho}

        for f in fractions:
            n_top = max(1, int(math.ceil(len(d) * f)))
            true_top = set(d.nlargest(n_top, "y_real")["element"].tolist())
            pred_top = set(d.nlargest(n_top, "y_pred_oof")["element"].tolist())
            overlap = len(true_top & pred_top) / float(n_top)
            rec["top_{:02d}_recovery".format(int(round(f * 100)))] = overlap
            top_sets[f].append(pred_top)

            tmp = d[["element", "y_real", "y_pred_oof", "pred_rank"]].copy()
            cutoff = d.nlargest(n_top, "y_pred_oof")["y_pred_oof"].min()
            tmp["fraction"] = f
            tmp["in_pred_top"] = tmp["y_pred_oof"] >= cutoff
            tmp["repeat"] = rep
            molecule_records.append(tmp)

        per_repeat.append(rec)

    repeat_df = pd.DataFrame(per_repeat)
    repeat_df.to_csv(model_dir / "ranking_per_repeat.csv", index=False)

    # Frequência de cada molécula aparecer no top em cada fração.
    if molecule_records:
        long = pd.concat(molecule_records, ignore_index=True)
        freq = (
            long.groupby(["element", "fraction"], as_index=False)
            .agg(
                top_frequency=("in_pred_top", "mean"),
                mean_pred_rank=("pred_rank", "mean"),
                sd_pred_rank=("pred_rank", "std"),
                y_real=("y_real", "first"),
            )
        )
    else:
        freq = pd.DataFrame()
    freq.to_csv(model_dir / "ranking_per_molecule.csv", index=False)

    summary = {
        "ranking_spearman_mean": float(repeat_df["spearman_rank"].mean()),
        "ranking_spearman_sd": float(repeat_df["spearman_rank"].std(ddof=1)),
    }
    for f in fractions:
        col = "top_{:02d}_recovery".format(int(round(f * 100)))
        summary[col + "_mean"] = float(repeat_df[col].mean())
        summary[col + "_sd"] = float(repeat_df[col].std(ddof=1))
        summary[
            "top_{:02d}_pairwise_jaccard".format(int(round(f * 100)))
        ] = mean_pairwise_jaccard(top_sets[f])

    return summary


def residual_summary(molecule_df):
    low = molecule_df[molecule_df["activity_group"] == "low"]
    high = molecule_df[molecule_df["activity_group"] == "high"]
    extremes = molecule_df[
        molecule_df["activity_group"].isin(["low", "high"])
    ]
    sd_y = float(molecule_df["y_real"].std(ddof=1))
    sd_pred = float(molecule_df["mean_y_pred_OOF"].std(ddof=1))
    return {
        "low_mean_signed_error": float(low["signed_error_mean_prediction"].mean()),
        "high_mean_signed_error": float(high["signed_error_mean_prediction"].mean()),
        "extremes_fraction_toward_mean": float(extremes["toward_mean"].mean()),
        "extremes_mean_shrinkage_to_mean": float(
            extremes["shrinkage_to_mean"].mean()
        ),
        "sd_y_real": sd_y,
        "sd_mean_y_pred_OOF": sd_pred,
        "prediction_range_compression_ratio": (
            sd_pred / sd_y if sd_y > 0 else np.nan
        ),
        "max_abs_error_mean_prediction": float(
            molecule_df["abs_error_mean_prediction"].max()
        ),
        "median_abs_error_mean_prediction": float(
            molecule_df["abs_error_mean_prediction"].median()
        ),
    }


def y_randomization(row, helper, data, args, model_dir, observed_score):
    if args.skip_y_randomization or args.y_randomizations <= 0:
        return {}

    X = data["X"].reset_index(drop=True)
    y = data["y"].reset_index(drop=True)
    rng = np.random.RandomState(args.random_state + 777777)
    perm_rows = []

    for perm_id in range(1, args.y_randomizations + 1):
        y_perm = pd.Series(rng.permutation(y.to_numpy()))
        seed = args.random_state + perm_id * 313
        splits = helper.make_cv_indices(y_perm, args.yrand_folds, seed)
        all_true, all_pred = [], []

        for fold_id, (fit_idx, valid_idx) in enumerate(splits, start=1):
            pipeline, space = helper.make_pipeline(
                row["Regressor"], seed + fold_id
            )

            if args.yrand_mode == "retune":
                inner = helper.make_cv_indices(
                    y_perm.iloc[fit_idx],
                    min(args.inner_folds, max(2, len(fit_idx) // 5)),
                    seed + fold_id * 17,
                )
                search = helper.make_search(
                    pipeline=pipeline,
                    space=space,
                    inner_splits=inner,
                    n_iter=args.n_iter,
                    random_state=seed + fold_id,
                    n_jobs=args.n_jobs,
                )
                search.fit(X.iloc[fit_idx], y_perm.iloc[fit_idx])
                est = search.best_estimator_
            else:
                est = apply_best_params(pipeline, row)
                est.fit(X.iloc[fit_idx], y_perm.iloc[fit_idx])

            pred = np.asarray(est.predict(X.iloc[valid_idx]), dtype=float)
            all_pred.extend(pred.tolist())
            all_true.extend(y_perm.iloc[valid_idx].to_numpy(dtype=float).tolist())

        m = metrics(np.asarray(all_true), np.asarray(all_pred))
        perm_rows.append({
            "permutation": perm_id,
            "q2_r2": m["r2"],
            "rmse": m["rmse"],
            "mae": m["mae"],
            "spearman": m["spearman"],
        })

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(model_dir / "y_randomization.csv", index=False)

    exceed = int((perm_df["q2_r2"] >= observed_score).sum())
    p_emp = (1.0 + exceed) / float(args.y_randomizations + 1)
    return {
        "yrand_n": int(args.y_randomizations),
        "yrand_q2_mean": float(perm_df["q2_r2"].mean()),
        "yrand_q2_median": float(perm_df["q2_r2"].median()),
        "yrand_q2_p95": float(perm_df["q2_r2"].quantile(0.95)),
        "yrand_spearman_mean": float(perm_df["spearman"].mean()),
        "yrand_empirical_p": float(p_emp),
    }


def external_test_residuals(row, model_dir):
    yr = parse_list(row.get("test_y_real"))
    yp = parse_list(row.get("test_y_pred"))
    elems = parse_list(row.get("test_elements"))
    if not yr or not yp or len(yr) != len(yp):
        return {}
    if not elems or len(elems) != len(yr):
        elems = list(range(len(yr)))
    d = pd.DataFrame({
        "element": elems,
        "y_real": np.asarray(yr, dtype=float),
        "y_pred": np.asarray(yp, dtype=float),
    })
    d["signed_error"] = d["y_pred"] - d["y_real"]
    d["abs_error"] = d["signed_error"].abs()
    d["squared_error"] = d["signed_error"] ** 2
    d.sort_values("abs_error", ascending=False).to_csv(
        model_dir / "external_test_residuals.csv", index=False
    )
    return {
        "external_test_SSE": float(d["squared_error"].sum()),
        "external_test_max_abs_error": float(d["abs_error"].max()),
    }


def run_model(row, helper, summary_dir, args):
    rank = int(row["tuned_rank"])
    model_key = str(row["model_key"])
    model_dir = args.output_dir / (
        "rank_{:03d}__{}".format(rank, slugify(model_key))
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    data = reconstruct_train(row, helper, summary_dir)
    pred_df, fold_df, molecule_df = run_repeated_cv(
        row, helper, data, args, model_dir
    )

    fractions = [
        float(x.strip()) for x in args.ranking_fractions.split(",") if x.strip()
    ]
    rank_summary = ranking_analysis(pred_df, fractions, model_dir)
    res_summary = residual_summary(molecule_df)

    cv_summary = {
        "mean_outer_r2": float(fold_df["outer_r2"].mean()),
        "sd_outer_r2": float(fold_df["outer_r2"].std(ddof=1)),
        "median_outer_r2": float(fold_df["outer_r2"].median()),
        "p05_outer_r2": float(fold_df["outer_r2"].quantile(0.05)),
        "mean_outer_rmse": float(fold_df["outer_rmse"].mean()),
        "mean_outer_mae": float(fold_df["outer_mae"].mean()),
        "mean_outer_spearman": float(fold_df["outer_spearman"].mean()),
    }

    yrand_summary = y_randomization(
        row=row,
        helper=helper,
        data=data,
        args=args,
        model_dir=model_dir,
        observed_score=cv_summary["mean_outer_r2"],
    )
    test_summary = external_test_residuals(row, model_dir)

    summary = {
        "tuned_rank": rank,
        "model_key": model_key,
        "file_name": row["file_name"],
        "Regressor": row["Regressor"],
        "n_train": len(data["X"]),
        "n_features_fixed": len(data["features"]),
        "cv_mode": args.cv_mode,
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
    }
    summary.update(cv_summary)
    summary.update(res_summary)
    summary.update(rank_summary)
    summary.update(yrand_summary)
    summary.update(test_summary)

    pd.DataFrame([summary]).to_csv(
        model_dir / "robustness_summary.csv", index=False
    )

    return summary, {
        "tuned_rank": rank,
        "model_key": model_key,
        "model_dir": str(model_dir.resolve()),
        "train_file": str(data["train_path"]),
        "model_path": str(data["model_path"]),
        "target_column": data["target"],
    }


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    helper = load_helper(args.tune_script)

    summary_path = args.tuning_summary.resolve()
    summary_dir = summary_path.parent
    table = pd.read_csv(summary_path)

    required = {
        "tuned_rank", "file_name", "Regressor", "model_key",
        "model_path", "train_file", "train_elements",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(
            "tuning_summary sem colunas necessárias: {}".format(missing)
        )

    if args.ranks:
        wanted = set(int(x.strip()) for x in args.ranks.split(",") if x.strip())
        table = table[table["tuned_rank"].astype(int).isin(wanted)].copy()

    all_summaries = []
    manifest = []
    errors = []

    for _, row in table.sort_values("tuned_rank").iterrows():
        rank = int(row["tuned_rank"])
        print("[robustness] rank={} {}".format(rank, row["model_key"]), flush=True)
        try:
            s, m = run_model(row, helper, summary_dir, args)
            all_summaries.append(s)
            manifest.append(m)
            pd.DataFrame(all_summaries).to_csv(
                args.output_dir / "robustness_all_models.csv", index=False
            )
            pd.DataFrame(manifest).to_csv(
                args.output_dir / "model_manifest.csv", index=False
            )
        except Exception as exc:
            print("[error] rank={}: {}".format(rank, exc), flush=True)
            errors.append({
                "tuned_rank": rank,
                "model_key": row["model_key"],
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            (args.output_dir / "errors.json").write_text(
                json.dumps(errors, indent=2), encoding="utf-8"
            )

    print("Concluído: {}".format(args.output_dir.resolve()), flush=True)


if __name__ == "__main__":
    main()
