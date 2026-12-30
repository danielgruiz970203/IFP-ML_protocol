#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
applicability_domain.py

Applicability Domain baseado em k-nearest neighbors.

ADg:
    espaço global = PubChemFP + IFP (EIFP/HIFP/FIFP/IFP).

ADm:
    espaço do modelo = somente as features efetivamente selecionadas e
    armazenadas no joblib do modelo.

Métrica:
    - file_name contendo "_bin_" => Jaccard/Tanimoto binário
    - file_name contendo "_cnt_" => generalized Tanimoto para contagens

Seleção automática de k:
    k = 1, 2, ..., floor(sqrt(n_train))
    O melhor k é selecionado usando as previsões OOF produzidas por
    robustness_validation.py e procurando o k em que:
       AD_score menor => erro absoluto OOF maior.
    Critérios, em ordem:
       1) Spearman(AD_score, abs_error) mais negativo;
       2) maior MAE_low_AD - MAE_high_AD;
       3) maior fração de repeats com rho < 0;
       4) menor k em empate.

Limiares finais:
    calculados por leave-one-out no training completo para o k escolhido:
       score >= P10  => inside_AD
       P5 <= score < P10 => borderline
       score < P5 => outside_AD

Saídas principais por modelo:
    k_selection_ADg.csv
    k_selection_ADm.csv
    ad_thresholds.csv
    training_reference_AD.csv
    external_test_AD.csv (quando test_elements existir)
    query_AD.csv (quando --query-file for informado)

Aliases operacionais:
    AD_score = ADm_score
    AD_state = ADm_state

Compatível com Python 3.7+.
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


FP_PREFIXES = ("pubchemfp", "eifp", "hifp", "fifp", "ifp")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tuning-summary", required=True, type=Path)
    p.add_argument("--tune-script", required=True, type=Path)
    p.add_argument("--robustness-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--ranks", default=None)
    p.add_argument(
        "--query-file",
        default=None,
        type=Path,
        help="Biblioteca nova opcional para calcular AD antes da triagem.",
    )
    p.add_argument(
        "--query-id-column",
        default=None,
        help="Coluna identificadora da query. Default: índice da linha.",
    )
    return p.parse_args(argv)


def load_helper(path):
    path = Path(path).resolve()
    module_name = "tune_helper_for_ad"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Não foi possível importar {}".format(path))
    module = importlib.util.module_from_spec(spec)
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
    for c in candidates:
        try:
            if c.exists():
                return c.resolve()
        except OSError:
            pass
    raise FileNotFoundError("Arquivo não encontrado: {}".format(raw))


def slugify(text):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(text))


def infer_metric(file_name):
    name = "_{}_".format(str(file_name).lower())
    if "_bin_" in name:
        return "jaccard"
    if "_cnt_" in name:
        return "tanimoto_cnt"
    raise ValueError(
        "file_name deve conter _bin_ ou _cnt_: {}".format(file_name)
    )


def global_features(frame, target):
    if target not in frame.columns:
        raise ValueError("Target ausente: {}".format(target))
    pos = frame.columns.get_loc(target)
    out = []
    for c in frame.columns[pos + 1:]:
        low = str(c).lower()
        if low.startswith(FP_PREFIXES):
            out.append(c)
    # ADg é explicitamente PubChemFP + IFP quando ambos estiverem presentes.
    if not out:
        raise ValueError("Nenhuma coluna PubChemFP/IFP encontrada para ADg.")
    return out


def model_features(row, summary_dir):
    path = resolve_existing_path(row["model_path"], summary_dir)
    payload = joblib.load(str(path))
    feats = payload.get("features")
    if not isinstance(feats, list) or not feats:
        raise ValueError("Joblib sem features: {}".format(path))
    target = payload.get("target_column", None)
    return [str(x) for x in feats], target


def to_numeric_matrix(frame, columns, label):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            "{} sem {} features. Primeiras: {}".format(
                label, len(missing), missing[:20]
            )
        )
    X = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            "{} contém valores não numéricos/NA em: {}".format(label, bad[:20])
        )
    return X.to_numpy(dtype=float)


def similarity_matrix(A, B, metric):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if metric == "jaccard":
        A = A > 0
        B = B > 0
        out = np.empty((A.shape[0], B.shape[0]), dtype=float)
        for i, row in enumerate(A):
            inter = np.logical_and(B, row).sum(axis=1).astype(float)
            union = np.logical_or(B, row).sum(axis=1).astype(float)
            out[i] = np.divide(
                inter, union,
                out=np.ones_like(inter, dtype=float),
                where=union != 0,
            )
        return out

    if metric == "tanimoto_cnt":
        dot = A.dot(B.T)
        aa = np.sum(A * A, axis=1)[:, None]
        bb = np.sum(B * B, axis=1)[None, :]
        denom = aa + bb - dot
        return np.divide(
            dot, denom,
            out=np.ones_like(dot, dtype=float),
            where=denom != 0,
        )

    raise ValueError("Métrica não suportada: {}".format(metric))


def knn_scores_from_similarity(S, k):
    if k < 1 or k > S.shape[1]:
        raise ValueError("k inválido: {}".format(k))
    # sort descendente; média top-k
    part = np.partition(S, S.shape[1] - k, axis=1)[:, -k:]
    return np.mean(part, axis=1)


def loo_scores(X, metric, k):
    S = similarity_matrix(X, X, metric)
    np.fill_diagonal(S, -np.inf)
    # remove o self efetivamente ao selecionar top-k
    return knn_scores_from_similarity(S, k)


def safe_spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan, np.nan
    res = spearmanr(a[mask], b[mask])
    rho = res.statistic if hasattr(res, "statistic") else res[0]
    p = res.pvalue if hasattr(res, "pvalue") else res[1]
    return float(rho), float(p)


def classify(scores, p5, p10):
    out = []
    for s in scores:
        if s >= p10:
            out.append("inside_AD")
        elif s >= p5:
            out.append("borderline")
        else:
            out.append("outside_AD")
    return out


def find_robustness_model_dir(robustness_dir, rank, model_key):
    manifest = robustness_dir / "model_manifest.csv"
    if manifest.exists():
        m = pd.read_csv(manifest)
        hit = m[
            (m["tuned_rank"].astype(int) == int(rank))
            & (m["model_key"].astype(str) == str(model_key))
        ]
        if not hit.empty:
            p = Path(hit.iloc[0]["model_dir"])
            if p.exists():
                return p

    # fallback pelo padrão de nome.
    p = robustness_dir / (
        "rank_{:03d}__{}".format(int(rank), slugify(model_key))
    )
    if p.exists():
        return p
    raise FileNotFoundError(
        "Diretório de robustez não encontrado para rank={} {}".format(
            rank, model_key
        )
    )


def oof_k_table(oof, train_elements, X, metric, kmax):
    element_to_pos = {el: i for i, el in enumerate(train_elements)}
    rows = []

    # Calcula scores fold-specific: validation vs outer-train real daquele fold.
    for (rep, fold), d in oof.groupby(["repeat", "outer_fold"]):
        valid_positions = [element_to_pos[x] for x in d["element"].tolist()]
        valid_set = set(valid_positions)
        fit_positions = [
            i for i in range(len(train_elements)) if i not in valid_set
        ]
        S = similarity_matrix(
            X[valid_positions], X[fit_positions], metric
        )
        for k in range(1, kmax + 1):
            score = knn_scores_from_similarity(S, k)
            for j, (_, rr) in enumerate(d.reset_index(drop=True).iterrows()):
                rows.append({
                    "repeat": int(rep),
                    "outer_fold": int(fold),
                    "element": rr["element"],
                    "abs_error": float(rr["abs_error"]),
                    "k": k,
                    "AD_score": float(score[j]),
                })
    return pd.DataFrame(rows)


def select_best_k(k_long, kmax):
    summaries = []
    for k in range(1, kmax + 1):
        d = k_long[k_long["k"] == k].copy()

        # Uma observação por molécula: média ao longo dos repeats.
        mol = d.groupby("element", as_index=False).agg(
            AD_score=("AD_score", "mean"),
            abs_error=("abs_error", "mean"),
        )
        rho, p = safe_spearman(mol["AD_score"], mol["abs_error"])

        q20 = float(mol["AD_score"].quantile(0.20))
        q80 = float(mol["AD_score"].quantile(0.80))
        low = mol[mol["AD_score"] <= q20]
        high = mol[mol["AD_score"] >= q80]
        mae_low = float(low["abs_error"].mean()) if len(low) else np.nan
        mae_high = float(high["abs_error"].mean()) if len(high) else np.nan
        delta = mae_low - mae_high

        rep_rhos = []
        for rep, rd in d.groupby("repeat"):
            rr, _ = safe_spearman(rd["AD_score"], rd["abs_error"])
            if np.isfinite(rr):
                rep_rhos.append(rr)

        summaries.append({
            "k": k,
            "spearman_AD_vs_abs_error": rho,
            "p_value": p,
            "MAE_low_AD": mae_low,
            "MAE_high_AD": mae_high,
            "delta_MAE_low_minus_high": delta,
            "repeat_rho_median": (
                float(np.median(rep_rhos)) if rep_rhos else np.nan
            ),
            "repeat_negative_rho_fraction": (
                float(np.mean(np.asarray(rep_rhos) < 0))
                if rep_rhos else np.nan
            ),
        })

    s = pd.DataFrame(summaries)

    # Regra: regiões de AD alto devem ter erro menor.
    eligible = s[
        (s["spearman_AD_vs_abs_error"] < 0)
        & (s["delta_MAE_low_minus_high"] > 0)
    ].copy()

    target = eligible if not eligible.empty else s.copy()
    target = target.sort_values(
        [
            "spearman_AD_vs_abs_error",
            "delta_MAE_low_minus_high",
            "repeat_negative_rho_fraction",
            "k",
        ],
        ascending=[True, False, False, True],
        na_position="last",
    )
    best_k = int(target.iloc[0]["k"])
    s["selected_k"] = s["k"].astype(int) == best_k
    return best_k, s


def reconstruct(row, helper, summary_dir):
    train_path = resolve_existing_path(row["train_file"], summary_dir)
    frame = helper.load_dataset(train_path)

    train_elements = parse_list(row.get("train_elements"))
    if not train_elements:
        raise ValueError("train_elements ausente.")
    train = frame.loc[train_elements].copy()

    feats_m, target = model_features(row, summary_dir)
    if not target:
        for candidate in ["pEC50_value", "pKi_value"]:
            if candidate in frame.columns:
                target = candidate
                break
    feats_g = global_features(frame, target)

    Xg = to_numeric_matrix(train, feats_g, "training ADg")
    Xm = to_numeric_matrix(train, feats_m, "training ADm")
    return {
        "train_path": train_path,
        "frame": frame,
        "train": train,
        "train_elements": train_elements,
        "target": target,
        "features_g": feats_g,
        "features_m": feats_m,
        "Xg": Xg,
        "Xm": Xm,
        "metric": infer_metric(row["file_name"]),
    }


def reference_thresholds(X, metric, k):
    scores = loo_scores(X, metric, k)
    p5 = float(np.quantile(scores, 0.05))
    p10 = float(np.quantile(scores, 0.10))
    return scores, p5, p10


def score_query(Xq, Xtrain, metric, k, p5, p10):
    S = similarity_matrix(Xq, Xtrain, metric)
    scores = knn_scores_from_similarity(S, k)
    states = classify(scores, p5, p10)
    return scores, states


def build_output(base, g_score, g_state, m_score, m_state):
    out = base.copy()
    out["ADg_score"] = g_score
    out["ADg_state"] = g_state
    out["ADm_score"] = m_score
    out["ADm_state"] = m_state
    # ADm é o AD operacional primário.
    out["AD_score"] = out["ADm_score"]
    out["AD_state"] = out["ADm_state"]
    return out


def evaluate_dataset(frame, ids, data, k_g, p5g, p10g, k_m, p5m, p10m):
    Xg = to_numeric_matrix(frame, data["features_g"], "query ADg")
    Xm = to_numeric_matrix(frame, data["features_m"], "query ADm")

    sg, stg = score_query(
        Xg, data["Xg"], data["metric"], k_g, p5g, p10g
    )
    sm, stm = score_query(
        Xm, data["Xm"], data["metric"], k_m, p5m, p10m
    )
    base = pd.DataFrame({"element": ids})
    return build_output(base, sg, stg, sm, stm)


def run_model(row, helper, summary_dir, args):
    rank = int(row["tuned_rank"])
    model_key = str(row["model_key"])
    model_dir = args.output_dir / (
        "rank_{:03d}__{}".format(rank, slugify(model_key))
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    robust_dir = find_robustness_model_dir(
        args.robustness_dir, rank, model_key
    )
    oof = pd.read_csv(robust_dir / "oof_predictions_long.csv")
    data = reconstruct(row, helper, summary_dir)

    n = len(data["train_elements"])
    kmax = max(1, int(math.floor(math.sqrt(n))))
    kmax = min(kmax, n - 1)

    # ADg
    long_g = oof_k_table(
        oof, data["train_elements"], data["Xg"], data["metric"], kmax
    )
    k_g, sel_g = select_best_k(long_g, kmax)
    sel_g.to_csv(model_dir / "k_selection_ADg.csv", index=False)

    # ADm
    long_m = oof_k_table(
        oof, data["train_elements"], data["Xm"], data["metric"], kmax
    )
    k_m, sel_m = select_best_k(long_m, kmax)
    sel_m.to_csv(model_dir / "k_selection_ADm.csv", index=False)

    # Thresholds finais LOO no training completo.
    ref_g, p5g, p10g = reference_thresholds(
        data["Xg"], data["metric"], k_g
    )
    ref_m, p5m, p10m = reference_thresholds(
        data["Xm"], data["metric"], k_m
    )

    train_ref = pd.DataFrame({
        "element": data["train_elements"],
        "ADg_score_LOO": ref_g,
        "ADg_state_LOO": classify(ref_g, p5g, p10g),
        "ADm_score_LOO": ref_m,
        "ADm_state_LOO": classify(ref_m, p5m, p10m),
    })
    train_ref["AD_score_LOO"] = train_ref["ADm_score_LOO"]
    train_ref["AD_state_LOO"] = train_ref["ADm_state_LOO"]
    train_ref.to_csv(model_dir / "training_reference_AD.csv", index=False)

    thresholds = pd.DataFrame([
        {
            "AD": "ADg",
            "metric": data["metric"],
            "n_train": n,
            "kmax": kmax,
            "selected_k": k_g,
            "P5": p5g,
            "P10": p10g,
            "n_features": len(data["features_g"]),
        },
        {
            "AD": "ADm",
            "metric": data["metric"],
            "n_train": n,
            "kmax": kmax,
            "selected_k": k_m,
            "P5": p5m,
            "P10": p10m,
            "n_features": len(data["features_m"]),
        },
    ])
    thresholds.to_csv(model_dir / "ad_thresholds.csv", index=False)

    # Test externo original, se disponível.
    test_elements = parse_list(row.get("test_elements"))
    test_summary = {}
    if test_elements:
        test_frame = data["frame"].loc[test_elements].copy()
        out_test = evaluate_dataset(
            test_frame, test_elements, data,
            k_g, p5g, p10g, k_m, p5m, p10m
        )
        if data["target"] in test_frame.columns:
            out_test["y_real"] = pd.to_numeric(
                test_frame[data["target"]], errors="coerce"
            ).to_numpy()
        out_test.to_csv(model_dir / "external_test_AD.csv", index=False)
        test_summary = {
            "test_ADg_inside_fraction": float(
                (out_test["ADg_state"] == "inside_AD").mean()
            ),
            "test_ADm_inside_fraction": float(
                (out_test["ADm_state"] == "inside_AD").mean()
            ),
            "test_ADg_outside_fraction": float(
                (out_test["ADg_state"] == "outside_AD").mean()
            ),
            "test_ADm_outside_fraction": float(
                (out_test["ADm_state"] == "outside_AD").mean()
            ),
        }

    # Biblioteca nova opcional.
    if args.query_file is not None:
        q = helper.load_dataset(args.query_file)
        if args.query_id_column and args.query_id_column in q.columns:
            qids = q[args.query_id_column].tolist()
        else:
            qids = q.index.tolist()
        out_q = evaluate_dataset(
            q, qids, data,
            k_g, p5g, p10g, k_m, p5m, p10m
        )
        out_q.to_csv(model_dir / "query_AD.csv", index=False)

    best_g = sel_g[sel_g["selected_k"]].iloc[0]
    best_m = sel_m[sel_m["selected_k"]].iloc[0]
    summary = {
        "tuned_rank": rank,
        "model_key": model_key,
        "metric": data["metric"],
        "n_train": n,
        "ADg_k": k_g,
        "ADg_P5": p5g,
        "ADg_P10": p10g,
        "ADg_rho_error": float(best_g["spearman_AD_vs_abs_error"]),
        "ADg_delta_MAE": float(best_g["delta_MAE_low_minus_high"]),
        "ADm_k": k_m,
        "ADm_P5": p5m,
        "ADm_P10": p10m,
        "ADm_rho_error": float(best_m["spearman_AD_vs_abs_error"]),
        "ADm_delta_MAE": float(best_m["delta_MAE_low_minus_high"]),
        "ADg_n_features": len(data["features_g"]),
        "ADm_n_features": len(data["features_m"]),
    }
    summary.update(test_summary)
    pd.DataFrame([summary]).to_csv(
        model_dir / "ad_summary.csv", index=False
    )
    return summary


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    helper = load_helper(args.tune_script)

    summary_path = args.tuning_summary.resolve()
    summary_dir = summary_path.parent
    table = pd.read_csv(summary_path)

    if args.ranks:
        wanted = set(int(x.strip()) for x in args.ranks.split(",") if x.strip())
        table = table[table["tuned_rank"].astype(int).isin(wanted)].copy()

    all_summaries = []
    errors = []

    for _, row in table.sort_values("tuned_rank").iterrows():
        rank = int(row["tuned_rank"])
        print("[AD] rank={} {}".format(rank, row["model_key"]), flush=True)
        try:
            s = run_model(row, helper, summary_dir, args)
            all_summaries.append(s)
            pd.DataFrame(all_summaries).to_csv(
                args.output_dir / "ad_all_models.csv", index=False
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
