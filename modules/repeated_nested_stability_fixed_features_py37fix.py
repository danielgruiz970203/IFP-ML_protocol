#!/usr/bin/env python3
"""
repeated_nested_stability_fixed_features.py

Repeated nested CV para estudar a estabilidade de pipelines já finalistas,
mantendo EXATAMENTE os 64 compostos de treino registrados em `train_elements`
e as features fixas salvas no .joblib gerado por tune_fixed_features.

O test externo original NÃO é utilizado neste script.

Para cada modelo:
1. Reconstrói os 64 compostos usando `train_elements`.
2. Executa Repeated Nested CV:
   - outer CV repetida => previsões OOF;
   - inner CV => tuning do regressor dentro de cada outer-train.
3. Para cada molécula calcula:
      mean_y_pred_OOF
      sd_y_pred_OOF
      abs_error_OOF
      signed_error_OOF
4. Diagnostica regressão para a média nos extremos de pEC50.
5. Calcula applicability domain (AD) em cada outer fold:
   A) espaço COMPLETO de fingerprints usado para o split;
   B) espaço das FEATURES FIXAS efetivamente utilizadas pelo modelo.
   Para cada molécula de validação, a similaridade é calculada apenas contra
   o outer-train daquele fold (nunca contra ela mesma).

IMPORTANTE
----------
Este script faz nested CV do TUNING com features fixas. Ele NÃO refaz a etapa
original de seleção de features em cada outer fold. Portanto, responde:
"quão estável é o pipeline finalista com este conjunto de features?"
e não:
"qual seria o desempenho de um pipeline completamente aninhado incluindo
nova seleção de features em cada outer fold?"

Uso típico
----------
python repeated_nested_stability_fixed_features.py \
    --tuning-summary tuning_summary.csv \
    --tune-script tune_fixed_features_test_elements_predictions.py \
    --ranks 1,2,3,4,5 \
    --outer-folds 5 \
    --repeats 20 \
    --inner-folds 5 \
    --n-iter 60 \
    --n-jobs 12 \
    --output-dir stability_results
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
from typing import Any
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tuning-summary", required=True, type=Path)
    p.add_argument(
        "--tune-script",
        required=True,
        type=Path,
        help=(
            "Script tune_fixed_features_test_elements_predictions.py usado para "
            "gerar os modelos. O programa reutiliza exatamente suas funções "
            "make_pipeline/make_search/make_cv_indices."
        ),
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--ranks",
        default=None,
        help="Ranks de tuning separados por vírgula. Ex.: 1,2,5. Default: todos.",
    )
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--inner-folds", type=int, default=5)
    p.add_argument("--n-iter", type=int, default=60)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--extreme-quantile",
        type=float,
        default=0.20,
        help="Fração usada para definir extremos inferior/superior (default 0.20).",
    )
    return p.parse_args()


def load_helper(path: Path):
    path = path.resolve()
    module_name = "tune_helper"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível importar {path}")

    module = importlib.util.module_from_spec(spec)

    # Necessário especialmente no Python 3.7:
    # dataclasses consulta sys.modules durante a criação da classe.
    # Sem registrar o módulo antes de exec_module(), cls.__module__
    # pode apontar para um nome ainda inexistente em sys.modules.
    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    return module


def parse_serialized_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    # pandas salva listas Python como "[1, 2, 3]"; JSON também funciona aqui.
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = ast.literal_eval(text)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Esperava uma lista, obtive: {type(parsed).__name__}")
    return list(parsed)


def safe_float_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def jaccard_binary_to_train(x_valid: np.ndarray, x_fit: np.ndarray) -> np.ndarray:
    """max Jaccard de cada linha de x_valid contra todas as linhas de x_fit."""
    a = (np.asarray(x_valid) > 0).astype(np.uint8)
    b = (np.asarray(x_fit) > 0).astype(np.uint8)
    out = np.empty(a.shape[0], dtype=float)

    for i, row in enumerate(a):
        inter = np.logical_and(b, row).sum(axis=1)
        union = np.logical_or(b, row).sum(axis=1)
        sims = np.divide(
            inter,
            union,
            out=np.ones_like(inter, dtype=float),
            where=union != 0,
        )
        out[i] = float(np.max(sims))
    return out


def tanimoto_count_to_train(x_valid: np.ndarray, x_fit: np.ndarray) -> np.ndarray:
    """max generalized Tanimoto para fingerprints de contagem."""
    a = np.asarray(x_valid, dtype=float)
    b = np.asarray(x_fit, dtype=float)
    b_norm = np.sum(b * b, axis=1)
    out = np.empty(a.shape[0], dtype=float)

    for i, row in enumerate(a):
        dot = b @ row
        denom = b_norm + np.sum(row * row) - dot
        sims = np.divide(
            dot,
            denom,
            out=np.ones_like(dot, dtype=float),
            where=denom != 0,
        )
        out[i] = float(np.max(sims))
    return out


def max_similarity(x_valid, x_fit, metric: str) -> np.ndarray:
    metric = str(metric).lower()
    if metric in {"jaccard", "tanimoto", "tanimoto_bin"}:
        return jaccard_binary_to_train(x_valid, x_fit)
    if metric in {"tanimoto_cnt", "count_tanimoto"}:
        return tanimoto_count_to_train(x_valid, x_fit)
    raise ValueError(
        f"Métrica de AD não suportada: {metric}. "
        "Use representações _bin_ (jaccard) ou _cnt_ (tanimoto_cnt)."
    )


def corr_or_nan(x, y):
    x = safe_float_array(x)
    y = safe_float_array(y)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    res = spearmanr(x[mask], y[mask])
    stat = res.statistic if hasattr(res, "statistic") else res[0]
    pval = res.pvalue if hasattr(res, "pvalue") else res[1]
    return float(stat), float(pval)


# ---------------------------------------------------------------------------
# Reconstrução exata do modelo/dados
# ---------------------------------------------------------------------------

def resolve_existing_path(raw: str, summary_dir: Path) -> Path:
    raw = str(raw).strip()
    p = Path(raw).expanduser()

    candidates = []

    # 1. Caminho exatamente como está no CSV
    candidates.append(p)

    # 2. Relativo ao diretório onde está tuning_summary.csv
    candidates.append(summary_dir / p)

    # 3. Relativo ao pai do diretório do tuning_summary
    candidates.append(summary_dir.parent / p)

    # 4. Caso o CSV tenha salvo:
    #    a7t_top_models_100iter_ff0/models/...
    # e summary_dir já seja:
    #    .../a7t_top_models_100iter_ff0
    if not p.is_absolute():
        parts = p.parts

        if parts and parts[0] == summary_dir.name:
            candidates.append(
                summary_dir.joinpath(*parts[1:])
            )

        # Também tenta localizar simplesmente por models/<arquivo>
        if "models" in parts:
            idx = parts.index("models")
            candidates.append(
                summary_dir.joinpath(*parts[idx:])
            )

    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate.resolve()
        except OSError:
            pass

    attempted = "\n".join(
        f"  - {candidate}" for candidate in candidates
    )

    raise FileNotFoundError(
        f"Arquivo não encontrado: {raw}\n"
        f"Caminhos tentados:\n{attempted}"
    )


def get_exact_features(row: pd.Series, summary_dir: Path) -> list[str]:
    model_path = resolve_existing_path(row["model_path"], summary_dir)
    payload = joblib.load(model_path)
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError(f"O joblib não contém lista 'features': {model_path}")
    return [str(x) for x in features]


def reconstruct_train(row: pd.Series, helper, summary_dir: Path):
    train_path = resolve_existing_path(row["train_file"], summary_dir)
    frame = helper.load_dataset(train_path)

    elements = parse_serialized_list(row["train_elements"])
    if not elements:
        raise ValueError(
            "A linha não possui train_elements. Gere o tuning_summary com "
            "--evaluate-test usando a versão modificada do script."
        )

    # train_elements são índices originais preservados pelo DataFrame.
    missing_idx = [idx for idx in elements if idx not in frame.index]
    if missing_idx:
        raise ValueError(
            f"{len(missing_idx)} train_elements não existem em {train_path}. "
            f"Primeiros: {missing_idx[:10]}"
        )

    train_frame = frame.loc[elements].copy()
    features = get_exact_features(row, summary_dir)

    target_column = joblib.load(
        resolve_existing_path(row["model_path"], summary_dir)
    ).get("target_column", "pKi_value")

    x_selected, y = helper.prepare_xy(
        train_frame,
        features,
        target_column,
        str(train_path),
    )

    # Espaço completo que pertencia à representação do split.
    x_all, y_all, split_features = helper.prepare_split_xy(
        train_frame,
        target_column,
        row["file_name"],
        str(train_path),
    )

    metric = helper.infer_spxy_metric(row["file_name"], None)

    return {
        "train_path": train_path,
        "train_frame": train_frame,
        "elements": elements,
        "features": features,
        "target_column": target_column,
        "x_selected": x_selected,
        "x_all": x_all,
        "y": y,
        "split_features": split_features,
        "metric": metric,
    }


# ---------------------------------------------------------------------------
# Repeated nested CV + OOF + AD
# ---------------------------------------------------------------------------

def run_one_model(
    row: pd.Series,
    helper,
    summary_dir: Path,
    output_dir: Path,
    outer_folds: int,
    repeats: int,
    inner_folds: int,
    n_iter: int,
    n_jobs: int,
    random_state: int,
    extreme_quantile: float,
):
    data = reconstruct_train(row, helper, summary_dir)

    x = data["x_selected"]
    x_all = data["x_all"]
    y = data["y"]
    elements = data["elements"]
    metric = data["metric"]

    rank = int(row["tuned_rank"])
    model_key = str(row["model_key"])
    slug = (
        f"rank_{rank:03d}__"
        + "".join(c if c.isalnum() or c in "._-" else "_" for c in model_key)
    )

    model_dir = output_dir / slug
    model_dir.mkdir(parents=True, exist_ok=True)

    prediction_rows = []
    fold_rows = []

    for repeat_id in range(1, repeats + 1):
        seed = random_state + (repeat_id - 1) * 1009

        outer_splits = helper.make_cv_indices(y, outer_folds, seed)

        for outer_fold, (fit_idx, valid_idx) in enumerate(outer_splits, start=1):
            # Tuning inteiramente dentro do outer-train.
            pipeline, space = helper.make_pipeline(row["Regressor"], seed)

            inner_splits = helper.make_cv_indices(
                y.iloc[fit_idx],
                inner_folds,
                seed + 17,
            )

            search = helper.make_search(
                pipeline=pipeline,
                space=space,
                inner_splits=inner_splits,
                n_iter=n_iter,
                random_state=seed,
                n_jobs=n_jobs,
            )

            search.fit(x.iloc[fit_idx], y.iloc[fit_idx])
            y_pred = safe_float_array(search.predict(x.iloc[valid_idx]))
            y_true = safe_float_array(y.iloc[valid_idx])

            metrics = helper.metric_row(y_true, y_pred)

            # AD usando somente o outer-train daquele fold.
            sim_all = max_similarity(
                x_all.iloc[valid_idx].to_numpy(),
                x_all.iloc[fit_idx].to_numpy(),
                metric,
            )
            sim_selected = max_similarity(
                x.iloc[valid_idx].to_numpy(),
                x.iloc[fit_idx].to_numpy(),
                metric,
            )

            fold_rows.append(
                {
                    "tuned_rank": rank,
                    "model_key": model_key,
                    "repeat": repeat_id,
                    "outer_fold": outer_fold,
                    "seed": seed,
                    "n_fit": len(fit_idx),
                    "n_valid": len(valid_idx),
                    "outer_r2": metrics["r2"],
                    "outer_rmse": metrics["rmse"],
                    "outer_mae": metrics["mae"],
                    "outer_spearman": metrics["spearman"],
                    "inner_best_r2": float(search.best_score_),
                    "best_params": json.dumps(
                        helper.json_safe(search.best_params_),
                        sort_keys=True,
                    ),
                }
            )

            for local_pos, idx in enumerate(valid_idx):
                prediction_rows.append(
                    {
                        "tuned_rank": rank,
                        "model_key": model_key,
                        "repeat": repeat_id,
                        "outer_fold": outer_fold,
                        "train_position": int(idx),
                        "element": elements[int(idx)],
                        "y_real": float(y.iloc[idx]),
                        "y_pred_oof": float(y_pred[local_pos]),
                        "signed_error": float(y_pred[local_pos] - y.iloc[idx]),
                        "abs_error": float(abs(y_pred[local_pos] - y.iloc[idx])),
                        "squared_error": float(
                            (y_pred[local_pos] - y.iloc[idx]) ** 2
                        ),
                        "max_similarity_all_fp": float(sim_all[local_pos]),
                        "max_similarity_selected_features": float(
                            sim_selected[local_pos]
                        ),
                    }
                )

    pred_df = pd.DataFrame(prediction_rows)
    fold_df = pd.DataFrame(fold_rows)

    # Cada molécula terá exatamente 1 previsão por repeat.
    expected = repeats
    counts = pred_df.groupby("element").size()
    if not (counts == expected).all():
        raise RuntimeError(
            "Número inesperado de previsões OOF por molécula. "
            f"Esperado={expected}; observado={counts.value_counts().to_dict()}"
        )

    y_mean = float(y.mean())
    q_low = float(y.quantile(extreme_quantile))
    q_high = float(y.quantile(1.0 - extreme_quantile))

    molecule_df = (
        pred_df.groupby(["element", "train_position", "y_real"], as_index=False)
        .agg(
            mean_y_pred_OOF=("y_pred_oof", "mean"),
            sd_y_pred_OOF=("y_pred_oof", "std"),
            median_y_pred_OOF=("y_pred_oof", "median"),
            mean_abs_error_OOF=("abs_error", "mean"),
            mean_squared_error_OOF=("squared_error", "mean"),
            mean_max_similarity_all_fp=("max_similarity_all_fp", "mean"),
            sd_max_similarity_all_fp=("max_similarity_all_fp", "std"),
            mean_max_similarity_selected_features=(
                "max_similarity_selected_features",
                "mean",
            ),
            sd_max_similarity_selected_features=(
                "max_similarity_selected_features",
                "std",
            ),
            n_oof_predictions=("y_pred_oof", "size"),
        )
    )

    molecule_df["abs_error_mean_prediction"] = np.abs(
        molecule_df["y_real"] - molecule_df["mean_y_pred_OOF"]
    )
    molecule_df["signed_error_mean_prediction"] = (
        molecule_df["mean_y_pred_OOF"] - molecule_df["y_real"]
    )

    def extreme_group(v):
        if v <= q_low:
            return "low"
        if v >= q_high:
            return "high"
        return "middle"

    molecule_df["activity_group"] = molecule_df["y_real"].map(extreme_group)

    # Prediction moves toward the global mean?
    molecule_df["toward_mean"] = (
        ((molecule_df["y_real"] < y_mean)
         & (molecule_df["mean_y_pred_OOF"] > molecule_df["y_real"]))
        |
        ((molecule_df["y_real"] > y_mean)
         & (molecule_df["mean_y_pred_OOF"] < molecule_df["y_real"]))
    )

    # >0 => previsão ficou mais perto da média global que o valor real.
    molecule_df["shrinkage_to_mean"] = (
        np.abs(molecule_df["y_real"] - y_mean)
        - np.abs(molecule_df["mean_y_pred_OOF"] - y_mean)
    )

    # Estatísticas de regressão para a média.
    low = molecule_df[molecule_df["activity_group"] == "low"]
    high = molecule_df[molecule_df["activity_group"] == "high"]
    extremes = molecule_df[molecule_df["activity_group"].isin(["low", "high"])]

    sd_real = float(molecule_df["y_real"].std(ddof=1))
    sd_pred = float(molecule_df["mean_y_pred_OOF"].std(ddof=1))
    compression_ratio = sd_pred / sd_real if sd_real > 0 else np.nan

    rho_all, p_all = corr_or_nan(
        molecule_df["mean_max_similarity_all_fp"],
        molecule_df["abs_error_mean_prediction"],
    )
    rho_sel, p_sel = corr_or_nan(
        molecule_df["mean_max_similarity_selected_features"],
        molecule_df["abs_error_mean_prediction"],
    )

    regression_summary = {
        "tuned_rank": rank,
        "model_key": model_key,
        "n_train": len(molecule_df),
        "repeats": repeats,
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "mean_y_train": y_mean,
        "extreme_quantile": extreme_quantile,
        "q_low": q_low,
        "q_high": q_high,
        "n_low": len(low),
        "n_high": len(high),
        "low_mean_signed_error": float(low["signed_error_mean_prediction"].mean()),
        "high_mean_signed_error": float(high["signed_error_mean_prediction"].mean()),
        "extremes_fraction_toward_mean": float(extremes["toward_mean"].mean()),
        "extremes_mean_shrinkage_to_mean": float(
            extremes["shrinkage_to_mean"].mean()
        ),
        "sd_y_real": sd_real,
        "sd_mean_y_pred_OOF": sd_pred,
        "prediction_range_compression_ratio": compression_ratio,
        "spearman_similarity_allfp_vs_abs_error": rho_all,
        "p_similarity_allfp_vs_abs_error": p_all,
        "spearman_similarity_selected_vs_abs_error": rho_sel,
        "p_similarity_selected_vs_abs_error": p_sel,
        "mean_outer_r2": float(fold_df["outer_r2"].mean()),
        "sd_outer_r2": float(fold_df["outer_r2"].std(ddof=1)),
        "median_outer_r2": float(fold_df["outer_r2"].median()),
        "mean_outer_rmse": float(fold_df["outer_rmse"].mean()),
        "mean_outer_mae": float(fold_df["outer_mae"].mean()),
        "mean_outer_spearman": float(fold_df["outer_spearman"].mean()),
    }

    pred_df.to_csv(model_dir / "oof_predictions_long.csv", index=False)
    molecule_df.sort_values(
        "abs_error_mean_prediction", ascending=False
    ).to_csv(model_dir / "oof_per_molecule.csv", index=False)
    fold_df.to_csv(model_dir / "outer_fold_metrics.csv", index=False)
    pd.DataFrame([regression_summary]).to_csv(
        model_dir / "stability_summary.csv",
        index=False,
    )

    # Extremos isolados para inspeção rápida.
    molecule_df[
        molecule_df["activity_group"].isin(["low", "high"])
    ].sort_values("y_real").to_csv(
        model_dir / "extreme_molecules.csv",
        index=False,
    )

    return regression_summary


def main():
    args = parse_args()

    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("outer-folds e inner-folds devem ser >=2")
    if args.repeats < 2:
        raise ValueError("Use pelo menos 2 repeats para calcular SD OOF")
    if not (0 < args.extreme_quantile < 0.5):
        raise ValueError("--extreme-quantile deve estar entre 0 e 0.5")

    helper = load_helper(args.tune_script)
    summary_path = args.tuning_summary.resolve()
    summary_dir = summary_path.parent
    summary = pd.read_csv(summary_path)

    required = {
        "tuned_rank",
        "file_name",
        "Regressor",
        "model_key",
        "model_path",
        "train_file",
        "train_elements",
    }
    missing = sorted(required - set(summary.columns))
    if missing:
        raise ValueError(
            f"tuning_summary não contém as colunas necessárias: {missing}"
        )

    if args.ranks:
        ranks = {
            int(x.strip())
            for x in args.ranks.split(",")
            if x.strip()
        }
        summary = summary[summary["tuned_rank"].astype(int).isin(ranks)].copy()
        if summary.empty:
            raise ValueError("Nenhum tuned_rank solicitado foi encontrado.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    errors = []

    for _, row in summary.sort_values("tuned_rank").iterrows():
        rank = int(row["tuned_rank"])
        print(f"[stability] rank={rank} {row['model_key']}", flush=True)
        try:
            result = run_one_model(
                row=row,
                helper=helper,
                summary_dir=summary_dir,
                output_dir=args.output_dir,
                outer_folds=args.outer_folds,
                repeats=args.repeats,
                inner_folds=args.inner_folds,
                n_iter=args.n_iter,
                n_jobs=args.n_jobs,
                random_state=args.random_state,
                extreme_quantile=args.extreme_quantile,
            )
            all_summaries.append(result)
            pd.DataFrame(all_summaries).to_csv(
                args.output_dir / "all_models_stability_summary.csv",
                index=False,
            )
        except Exception as exc:
            import traceback
            errors.append(
                {
                    "tuned_rank": rank,
                    "model_key": row["model_key"],
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[error] rank={rank}: {exc}", flush=True)
            (args.output_dir / "errors.json").write_text(
                json.dumps(errors, indent=2),
                encoding="utf-8",
            )

    if all_summaries:
        comparison = pd.DataFrame(all_summaries)

        # Ordenação diagnóstica, NÃO seleção baseada no test externo.
        comparison = comparison.sort_values(
            [
                "mean_outer_r2",
                "sd_outer_r2",
                "prediction_range_compression_ratio",
            ],
            ascending=[False, True, False],
        )
        comparison.to_csv(
            args.output_dir / "all_models_stability_summary.csv",
            index=False,
        )

    print(
        f"Concluído. Resultados em: {args.output_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
