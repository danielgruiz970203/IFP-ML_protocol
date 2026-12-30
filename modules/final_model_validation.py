#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
final_model_validation.py

Orquestrador da validação final:

final_model_validation.py
    |
    +-- robustness_validation.py
    |      +-- repeated CV / repeated nested CV
    |      +-- residuals
    |      +-- ranking stability
    |      +-- Y-randomization
    |
    +-- applicability_domain.py
           +-- ADg = PubChemFP + IFP
           +-- ADm = selected features
           +-- kNN AD com escolha automática de k

Ao final, combina robustness_all_models.csv + ad_all_models.csv em:
    final_validation_summary.csv

Compatível com Python 3.7+.
"""

from __future__ import print_function

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tuning-summary", required=True, type=Path)
    p.add_argument("--tune-script", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--ranks", default=None)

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
    )
    p.add_argument("--extreme-quantile", type=float, default=0.20)
    p.add_argument("--ranking-fractions", default="0.10,0.20,0.25")
    p.add_argument("--y-randomizations", type=int, default=100)
    p.add_argument(
        "--yrand-mode",
        choices=["fixed_params", "retune"],
        default="fixed_params",
    )
    p.add_argument("--yrand-folds", type=int, default=5)
    p.add_argument("--skip-y-randomization", action="store_true")

    p.add_argument("--query-file", default=None, type=Path)
    p.add_argument("--query-id-column", default=None)

    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--skip-ad", action="store_true")

    p.add_argument(
        "--robustness-script",
        type=Path,
        default=None,
        help="Default: robustness_validation.py no mesmo diretório.",
    )
    p.add_argument(
        "--ad-script",
        type=Path,
        default=None,
        help="Default: applicability_domain.py no mesmo diretório.",
    )
    return p.parse_args(argv)


def run(cmd):
    print("\n$ " + " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    here = Path(__file__).resolve().parent
    robustness_script = (
        args.robustness_script.resolve()
        if args.robustness_script
        else here / "robustness_validation.py"
    )
    ad_script = (
        args.ad_script.resolve()
        if args.ad_script
        else here / "applicability_domain.py"
    )

    robust_dir = args.output_dir / "robustness"
    ad_dir = args.output_dir / "applicability_domain"

    if not args.skip_robustness:
        cmd = [
            sys.executable, robustness_script,
            "--tuning-summary", args.tuning_summary,
            "--tune-script", args.tune_script,
            "--output-dir", robust_dir,
            "--outer-folds", str(args.outer_folds),
            "--repeats", str(args.repeats),
            "--inner-folds", str(args.inner_folds),
            "--n-iter", str(args.n_iter),
            "--n-jobs", str(args.n_jobs),
            "--random-state", str(args.random_state),
            "--cv-mode", args.cv_mode,
            "--extreme-quantile", str(args.extreme_quantile),
            "--ranking-fractions", args.ranking_fractions,
            "--y-randomizations", str(args.y_randomizations),
            "--yrand-mode", args.yrand_mode,
            "--yrand-folds", str(args.yrand_folds),
        ]
        if args.ranks:
            cmd += ["--ranks", args.ranks]
        if args.skip_y_randomization:
            cmd += ["--skip-y-randomization"]
        run(cmd)

    if not args.skip_ad:
        cmd = [
            sys.executable, ad_script,
            "--tuning-summary", args.tuning_summary,
            "--tune-script", args.tune_script,
            "--robustness-dir", robust_dir,
            "--output-dir", ad_dir,
        ]
        if args.ranks:
            cmd += ["--ranks", args.ranks]
        if args.query_file:
            cmd += ["--query-file", args.query_file]
        if args.query_id_column:
            cmd += ["--query-id-column", args.query_id_column]
        run(cmd)

    # Merge final.
    robust_csv = robust_dir / "robustness_all_models.csv"
    ad_csv = ad_dir / "ad_all_models.csv"

    frames = []
    if robust_csv.exists():
        frames.append(pd.read_csv(robust_csv))
    if ad_csv.exists():
        frames.append(pd.read_csv(ad_csv))

    if not frames:
        raise RuntimeError(
            "Nenhum resumo encontrado. Execute robustness e/ou AD."
        )

    final = frames[0]
    for other in frames[1:]:
        common = [
            c for c in ["tuned_rank", "model_key"]
            if c in final.columns and c in other.columns
        ]
        if not common:
            raise RuntimeError("Não há chave comum para combinar os resumos.")
        # Evita duplicar colunas além da chave.
        dup = [
            c for c in other.columns
            if c in final.columns and c not in common
        ]
        other = other.drop(columns=dup)
        final = final.merge(other, on=common, how="outer")

    # Ranking final NÃO usa o test externo.
    # Cria apenas uma prioridade diagnóstica transparente.
    score = pd.Series(0.0, index=final.index)
    if "mean_outer_r2" in final.columns:
        score += final["mean_outer_r2"].fillna(-1.0)
    if "mean_outer_spearman" in final.columns:
        score += 0.5 * final["mean_outer_spearman"].fillna(-1.0)
    if "sd_outer_r2" in final.columns:
        score -= 0.5 * final["sd_outer_r2"].fillna(1.0)
    if "yrand_empirical_p" in final.columns:
        score -= final["yrand_empirical_p"].fillna(1.0)
    if "ADm_rho_error" in final.columns:
        # rho mais negativo é melhor: -rho adiciona valor positivo.
        score += 0.25 * (-final["ADm_rho_error"].fillna(0.0))

    final["validation_priority_score"] = score
    final = final.sort_values(
        "validation_priority_score", ascending=False
    ).reset_index(drop=True)
    final.insert(0, "validation_rank", range(1, len(final) + 1))

    out = args.output_dir / "final_validation_summary.csv"
    final.to_csv(out, index=False)
    print("\nResumo final: {}".format(out.resolve()), flush=True)


if __name__ == "__main__":
    main()
