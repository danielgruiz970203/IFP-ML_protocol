#!/usr/bin/env python3
"""Tune regressors for ranked molecular models using fixed feature lists.

The script performs five tasks:

1. Reads a ranking table (.md, .csv, .tsv, or .xlsx).
2. Selects the top-N candidate pipelines using only robust-CV columns.
3. Resolves each candidate to its training data and fixed feature list through
   a manifest file.
4. Tunes only the regressor inside an inner CV and evaluates it in an outer CV.
5. Fits a final tuned model on all training molecules and saves results.

No feature selector is fitted by this script. The selected feature names are
loaded from disk and X is restricted to those columns before tuning starts.

The external test set is not evaluated unless --evaluate-test is explicitly
passed. Test metrics never participate in candidate ranking.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform, uniform
from sklearn.base import RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, RationalQuadratic, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR

try:
    from scipy.stats import spearmanr
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("scipy is required to calculate Spearman correlation") from exc

# These modules are intentionally imported from the same directory as this
# script. The project already defines the canonical seed and base regressors
# in main_run.py, while split_postprocessing.py delegates the Kennard-Stone
# implementation to Kennardstone.py.
try:
    from main_run import RANDOM_STATE as PROJECT_RANDOM_STATE
    from main_run import REGRESSORS_CORE
    from split_postprocessing import spxy_kennardstone
except ImportError as exc:  # pragma: no cover - gives a clearer deployment error
    raise ImportError(
        "tune_fixed_features.py must be placed in the same modules directory "
        "as main_run.py, split_postprocessing.py and Kennardstone.py."
    ) from exc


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

FEATURE_SUMMARY_PREFIX = "incvfeature(%)|"
FINGERPRINT_PREFIXES = ("pubchemfp", "eifp", "hifp", "fifp", "ifp")


@dataclass(frozen=True)
class Candidate:
    rank: int
    file_name: str
    regressor: str
    ranking_row: dict[str, Any]

    @property
    def model_key(self) -> str:
        return f"{self.file_name}::{self.regressor}"

    @property
    def slug(self) -> str:
        value = f"{self.file_name}__{self.regressor}"
        return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select top ranked pipelines and tune only their regressors using "
            "previously selected, fixed features."
        )
    )
    parser.add_argument("--ranking", required=True, type=Path, help="Ranking table (.md/.csv/.tsv/.xlsx).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--manifest",
        type=Path,
        help=(
            "CSV/TSV manifest mapping file_name + Regressor to train_file, "
            "features_file and optionally test_file."
        ),
    )
    source.add_argument(
        "--results-dir",
        type=Path,
        help=(
            "Folder containing the base XLSX files and the *_pp_summary_cv.csv "
            "files. Enables automatic reconstruction from file_name."
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for tuning outputs.")
    parser.add_argument(
        "--target-column",
        default="pKi_value",
        help="Target column in the base table (default: pKi_value).",
    )
    parser.add_argument(
        "--site",
        default=None,
        help="Optional site value used to filter a combined model-condition table.",
    )
    parser.add_argument(
        "--feature-frequency-min",
        type=float,
        default=0.0,
        help=(
            "Minimum value for incvfeature(%%)|feature columns. Default 0 uses "
            "every feature represented in the summary file."
        ),
    )
    parser.add_argument(
        "--split-column",
        default=None,
        help="Optional column identifying train/test rows in the XLSX file.",
    )
    parser.add_argument("--train-label", default="train", help="Label used by --split-column for training rows.")
    parser.add_argument("--test-label", default="test", help="Label used by --split-column for test rows.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help=(
            "Test fraction passed to spxy_kennardstone when no explicit split "
            "is available (default: 0.2, as in main_run.py)."
        ),
    )
    parser.add_argument(
        "--spxy-metric",
        default=None,
        help=(
            "Distance metric passed to spxy_kennardstone. If omitted, uses "
            "tanimoto_cnt when file_name contains _cnt_ and jaccard when it "
            "contains _bin_. Pass a value to override this inference manually."
        ),
    )
    parser.add_argument("--top-n", type=int, default=25, help="Number of candidates to tune (default: 25).")
    parser.add_argument(
        "--max-per-file",
        type=int,
        default=3,
        help="Maximum regressors retained for the same file_name; 0 disables the limit (default: 3).",
    )
    parser.add_argument("--min-q2", type=float, default=0.0, help="Minimum robust Q^2cv (default: 0).")
    parser.add_argument("--min-spearman", type=float, default=0.0, help="Minimum Spearmanrcv (default: 0).")
    parser.add_argument("--outer-folds", type=int, default=5, help="Outer CV folds (default: 5).")
    parser.add_argument("--inner-folds", type=int, default=5, help="Inner tuning CV folds (default: 5).")
    parser.add_argument(
        "--n-iter",
        type=int,
        default=60,
        help="RandomizedSearchCV iterations for each outer fold and final fit (default: 60).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=PROJECT_RANDOM_STATE,
        help=f"Random seed used by CV/search (default: {PROJECT_RANDOM_STATE}, from main_run.py).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs used by RandomizedSearchCV (default: -1).",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the final tuned fit on test_file. Disabled by default.",
    )
    parser.add_argument(
        "--only-ranks",
        default=None,
        help="Optional comma-separated candidate ranks, e.g. 1,2,5. Applied after top-N selection.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip candidates whose per-model summary JSON already exists.",
    )
    return parser.parse_args()


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().replace(r"\_", "_")


def clean_feature_name(value: Any) -> str:
    """Convert a summary feature label to the database column name.

    Summary files store selected features as columns such as
    ``incvfeature(%)|PubchemFP143``. The base XLSX stores the actual feature
    column as ``PubchemFP143``. This function removes that metadata prefix and
    also handles the escaped pipe sometimes present in Markdown exports.
    """
    name = clean_text(value).replace(r"\|", "|")
    prefix = FEATURE_SUMMARY_PREFIX
    if name.lower().startswith(prefix.lower()):
        name = name[len(prefix):].strip()
    return name


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    first_line = ""
    if path.is_file():
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            first_line = handle.readline()
    looks_like_markdown = first_line.count("|") >= 2

    if suffix in {".md", ".markdown", ""} or looks_like_markdown:
        frame = pd.read_csv(path, sep="|", skiprows=[1], dtype=str)
        if frame.shape[1] >= 3:
            frame = frame.iloc[:, 1:-1]
    elif suffix == ".csv":
        frame = pd.read_csv(path, dtype=str)
    elif suffix in {".tsv", ".txt"}:
        frame = pd.read_csv(path, sep="\t", dtype=str)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(path, dtype=str)
    else:
        raise ValueError(f"Unsupported table format: {path}")

    frame.columns = [clean_text(column) for column in frame.columns]
    for column in frame.columns:
        frame[column] = frame[column].map(clean_text)
    return frame


def numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def select_candidates(
    ranking: pd.DataFrame,
    top_n: int,
    max_per_file: int,
    min_q2: float,
    min_spearman: float,
) -> tuple[list[Candidate], pd.DataFrame]:
    required = {"file_name", "Regressor", "Q^2cv", "sdQ^2cv"}
    missing = sorted(required - set(ranking.columns))
    if missing:
        raise ValueError(f"Ranking table is missing required columns: {missing}")

    score_columns = [
        "Q^2cv",
        "sdQ^2cv",
        "Q^2cv)-(r^2tr",
        "RMSEcv",
        "MAEcv",
        "Spearmanrcv",
        "sdSpearmanrcv",
        "nfeaturescv",
    ]
    ranking = numeric(ranking.copy(), score_columns)
    valid = ranking["Q^2cv"].notna() & (ranking["Q^2cv"] > min_q2)
    if "Spearmanrcv" in ranking.columns:
        valid &= ranking["Spearmanrcv"].notna() & (ranking["Spearmanrcv"] >= min_spearman)
    ranking = ranking[valid].copy()

    # RMSEcv and MAEcv are negative sklearn scores in the supplied table.
    # Descending order therefore puts values closer to zero first.
    sort_columns = [
        "Q^2cv",
        "sdQ^2cv",
        "Q^2cv)-(r^2tr",
        "RMSEcv",
        "MAEcv",
        "Spearmanrcv",
        "sdSpearmanrcv",
        "nfeaturescv",
    ]
    sort_columns = [column for column in sort_columns if column in ranking.columns]
    ascending_map = {
        "Q^2cv": False,
        "sdQ^2cv": True,
        "Q^2cv)-(r^2tr": True,
        "RMSEcv": False,
        "MAEcv": False,
        "Spearmanrcv": False,
        "sdSpearmanrcv": True,
        "nfeaturescv": True,
    }
    ranking = ranking.sort_values(
        sort_columns,
        ascending=[ascending_map[column] for column in sort_columns],
        kind="mergesort",
    )

    selected_rows: list[pd.Series] = []
    counts: dict[str, int] = {}
    seen_keys: set[str] = set()
    for _, row in ranking.iterrows():
        file_name = clean_text(row["file_name"])
        regressor = clean_text(row["Regressor"])
        key = f"{file_name}::{regressor}"
        if key in seen_keys:
            continue
        if max_per_file > 0 and counts.get(file_name, 0) >= max_per_file:
            continue
        selected_rows.append(row)
        seen_keys.add(key)
        counts[file_name] = counts.get(file_name, 0) + 1
        if len(selected_rows) == top_n:
            break

    if len(selected_rows) < top_n:
        raise ValueError(
            f"Only {len(selected_rows)} candidates passed filters; requested {top_n}. "
            "Reduce --top-n or relax --min-q2/--min-spearman/--max-per-file."
        )

    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    selected.insert(0, "candidate_rank", np.arange(1, len(selected) + 1))
    candidates = [
        Candidate(
            rank=int(row["candidate_rank"]),
            file_name=clean_text(row["file_name"]),
            regressor=clean_text(row["Regressor"]),
            ranking_row=row.to_dict(),
        )
        for _, row in selected.iterrows()
    ]
    return candidates, selected


def read_manifest(path: Path) -> pd.DataFrame:
    manifest = read_table(path)
    required = {"file_name", "Regressor", "train_file", "features_file"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    manifest["file_name"] = manifest["file_name"].map(clean_text)
    manifest["Regressor"] = manifest["Regressor"].map(clean_text)
    duplicated = manifest.duplicated(["file_name", "Regressor"], keep=False)
    if duplicated.any():
        keys = manifest.loc[duplicated, ["file_name", "Regressor"]].to_dict("records")
        raise ValueError(f"Manifest contains duplicated model keys: {keys[:10]}")
    return manifest


def resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(clean_text(raw_path)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def canonical_regressor_name(value: Any) -> str:
    """Map ranking names and repr-like summary names to one canonical name."""
    text = clean_text(value).replace("\\n", " ")
    if "RandomForestRegressor" in text:
        return "RandomForest"
    if "ExtraTreesRegressor" in text:
        return "ExtraTrees"
    if "HistGradientBoostingRegressor" in text:
        return "HistGradientBoosting"
    if "GradientBoostingRegressor" in text:
        return "GradientBoosting"
    if "KNeighborsRegressor" in text:
        return "KNeighbors"
    if "GaussianProcessRegressor" in text:
        return "GaussianProcess"
    if "ElasticNet" in text:
        return "ElasticNet"
    if "LinearSVR" in text:
        return "LinearSVR"
    if "Ridge" in text:
        return "Ridge"
    # The original ranking calls the default SVR configuration SVR_RBF,
    # while the summary CSV stores it as SVR().
    if re.search(r"(^|[^A-Za-z])SVR(?:\(|$)", text):
        return "SVR_RBF"
    if "Lasso" in text:
        return "Lasso"
    return text


def summary_path_for(file_name: str, results_dir: Path) -> Path:
    return results_dir / f"{clean_text(file_name)}_pp_summary_cv.csv"


def base_path_for(file_name: str, selector: str, results_dir: Path) -> Path:
    file_name = clean_text(file_name)
    selector = clean_text(selector)
    suffix = f"_{selector}"
    if selector and file_name.endswith(suffix):
        base_stem = file_name[: -len(suffix)]
    else:
        base_stem = file_name

    candidates = [results_dir / f"{base_stem}.xlsx"]
    # Some databases are generated only in the PubChem-inclusive form. They
    # still contain the non-PubChem fingerprints, so they are valid sources
    # when the requested model does not use PubChemFP columns.
    if not base_stem.lower().endswith("_pubchemfp"):
        candidates.append(results_dir / f"{base_stem}_pubchemfp.xlsx")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Preserve the original path in the eventual error, while reporting all
    # attempted paths to make missing-data diagnosis straightforward.
    return candidates[0]


def read_delimited_file(path: Path) -> pd.DataFrame:
    """Read CSV/TSV files even when the extension does not match the separator."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        first_line = handle.readline()

    if "\t" in first_line:
        separator = "\t"
    elif first_line.count("|") >= 2:
        separator = "|"
    else:
        separator = ","

    frame = pd.read_csv(path, sep=separator, dtype=str)
    frame.columns = [clean_text(column).lstrip("\ufeff") for column in frame.columns]
    for column in frame.columns:
        frame[column] = frame[column].map(clean_text)
    return frame


def read_summary_for_candidate(
    file_name: str,
    regressor: str,
    results_dir: Path,
    selector: str = "",
) -> tuple[pd.Series, pd.DataFrame, Path]:
    path = summary_path_for(file_name, results_dir)
    if not path.exists():
        raise FileNotFoundError(f"Summary file not found: {path}")
    summary = read_delimited_file(path)
    if "Regressor" not in summary.columns:
        raise ValueError(f"Summary file lacks a Regressor column: {path}")
    summary["__canonical_regressor"] = summary["Regressor"].map(canonical_regressor_name)
    target = canonical_regressor_name(regressor)
    matches = summary[summary["__canonical_regressor"] == target]
    if selector and "Feature_selector" in summary.columns:
        selector_matches = matches[
            matches["Feature_selector"].map(clean_text) == clean_text(selector)
        ]
        if not selector_matches.empty:
            matches = selector_matches
    if matches.empty:
        available = sorted(summary["__canonical_regressor"].dropna().unique().tolist())
        raise ValueError(
            f"Regressor '{regressor}' was not found in {path}. "
            f"Canonical names available: {available}"
        )
    if len(matches) > 1:
        matches = matches.iloc[[0]]
    return matches.iloc[0], summary, path


def features_from_summary_row(summary_row: pd.Series, minimum_frequency: float) -> list[str]:
    features: list[str] = []
    for column, value in summary_row.items():
        normalized = clean_text(column).replace(r"\|", "|")
        if not normalized.lower().startswith(FEATURE_SUMMARY_PREFIX.lower()):
            continue
        feature_name = clean_feature_name(normalized)
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(numeric_value) and float(numeric_value) >= minimum_frequency:
            features.append(feature_name)
    features = list(dict.fromkeys(features))
    if not features:
        raise ValueError(
            "No fixed features were found in the summary row. Check the "
            "incvfeature(%)|feature columns or lower --feature-frequency-min."
        )
    return features


def enrich_ranking_from_summaries(ranking: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Attach CV metrics when the ranking file contains only model conditions."""
    if "Q^2cv" in ranking.columns:
        return ranking
    required = {"file_name", "Regressor"}
    missing = sorted(required - set(ranking.columns))
    if missing:
        raise ValueError(f"Model-condition table is missing columns: {missing}")

    metric_map = {
        "Q^2cv": "Q^2cv",
        "sdQ^2cv": "sdQ^2cv",
        "RMSEcv": "RMSEcv",
        "sdRMSEcv": "sdRMSEcv",
        "MAEcv": "MAEcv",
        "sdMAEcv": "sdMAEcv",
        "r^2_tr": "r^2_tr",
        "Ext_te": "Ext_te",
        "RMSEtr": "RMSEtr",
        "MAEtr": "MAEtr",
        "RMSEte": "RMSEte",
        "MAEte": "MAEte",
        "nfeaturescv": "nfeaturescv",
        "Q^2_Opt": "Q^2_Opt",
        "sdQ^2Opt": "sdQ^2Opt",
        "r^2_trOpt": "r^2_trOpt",
        "Ext_teOpt": "Ext_teOpt",
        "nfeaturesOpt": "nfeaturesOpt",
    }
    rows: list[dict[str, Any]] = []
    for _, source_row in ranking.iterrows():
        file_name = clean_text(source_row["file_name"])
        regressor = clean_text(source_row["Regressor"])
        selector = clean_text(source_row.get("selector_from_filename", ""))
        summary_row, _, _ = read_summary_for_candidate(
            file_name=file_name,
            regressor=regressor,
            results_dir=results_dir,
            selector=selector,
        )
        row = source_row.to_dict()
        for output_column, summary_column in metric_map.items():
            if summary_column in summary_row.index:
                row[output_column] = summary_row[summary_column]
        rows.append(row)
    return pd.DataFrame(rows)


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {path}")


def test_elements_from_frame(frame: pd.DataFrame) -> list[Any]:
    """Return the original row indices used as the external test set.

    The split operations in this script preserve the source DataFrame index.
    Therefore, for an XLSX read with pandas' default index, the values are
    zero-based row indices of the data table (the header is not counted).
    Keeping the values as native Python scalars also makes them serialize
    cleanly to both JSON and the summary CSV.
    """
    elements: list[Any] = []
    for value in frame.index.tolist():
        if isinstance(value, np.integer):
            elements.append(int(value))
        elif isinstance(value, np.floating) and float(value).is_integer():
            elements.append(int(value))
        else:
            elements.append(value)
    return elements


def load_features(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("features")
        if not isinstance(payload, list):
            raise ValueError(f"JSON feature file must be a list or contain a 'features' list: {path}")
        features = [clean_feature_name(item) for item in payload]
    elif suffix in {".csv", ".tsv"}:
        sep = "," if suffix == ".csv" else "\t"
        frame = pd.read_csv(path, sep=sep)
        column = "feature" if "feature" in frame.columns else frame.columns[0]
        features = [clean_feature_name(item) for item in frame[column].tolist()]
    else:
        features = [
            clean_feature_name(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    features = [feature for feature in features if feature]
    features = list(dict.fromkeys(features))
    if not features:
        raise ValueError(f"No features were found in {path}")
    return features


def prepare_xy(
    frame: pd.DataFrame,
    features: list[str],
    target_column: str,
    source_name: str,
) -> tuple[pd.DataFrame, pd.Series]:
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' not found in {source_name}")

    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise ValueError(
            f"{source_name} is missing {len(missing)} selected features. "
            f"First missing features: {missing[:20]}"
        )
    if target_column in features:
        raise ValueError(f"Target column '{target_column}' cannot be part of the fixed feature list")

    # Only fingerprint columns selected in the summary are allowed to enter X.
    # This prevents identifiers, metadata, split labels and other descriptors
    # from being silently included in the tuning stage.
    non_fingerprint = [
        feature for feature in features
        if not clean_text(feature).lower().startswith(FINGERPRINT_PREFIXES)
    ]
    if non_fingerprint:
        raise ValueError(
            f"Non-fingerprint columns were requested from {source_name}: "
            f"{non_fingerprint[:20]}"
        )

    target_position = frame.columns.get_loc(target_column)
    before_target = [
        feature for feature in features
        if frame.columns.get_loc(feature) <= target_position
    ]
    if before_target:
        raise ValueError(
            f"Selected fingerprint columns must occur after '{target_column}' "
            f"in {source_name}. Invalid columns: {before_target[:20]}"
        )

    x = frame.loc[:, features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(frame[target_column], errors="coerce")
    if y.isna().any():
        raise ValueError(f"Target column contains missing/non-numeric values in {source_name}")
    return x, y


def fingerprint_columns_for_split(
    frame: pd.DataFrame,
    target_column: str,
    file_name: str,
    source_name: str,
) -> list[str]:
    """Return all eligible fingerprint columns used to construct the SPXY split.

    The split must be generated before applying the model-specific feature
    list. The file_name determines whether PubChemFP columns belong to this
    representation, even when the physical XLSX is the PubChem-inclusive
    fallback file.
    """
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' not found in {source_name}")

    target_position = frame.columns.get_loc(target_column)
    uses_pubchem = "pubchemfp" in clean_text(file_name).lower()
    columns: list[str] = []
    for column in frame.columns[target_position + 1:]:
        normalized = clean_text(column).lower()
        if not normalized.startswith(FINGERPRINT_PREFIXES):
            continue
        if normalized.startswith("pubchemfp") and not uses_pubchem:
            continue
        columns.append(column)

    if not columns:
        representation = "com PubchemFP" if uses_pubchem else "sem PubchemFP"
        raise ValueError(
            f"No fingerprint columns were found after '{target_column}' in {source_name} "
            f"for the representation {representation}."
        )
    return columns


def prepare_split_xy(
    frame: pd.DataFrame,
    target_column: str,
    file_name: str,
    source_name: str,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare the complete fingerprint space for the SPXY/Kennard-Stone split."""
    split_features = fingerprint_columns_for_split(
        frame=frame,
        target_column=target_column,
        file_name=file_name,
        source_name=source_name,
    )
    x = frame.loc[:, split_features].apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any():
        missing_values = x.columns[x.isna().any()].tolist()
        raise ValueError(
            f"The complete fingerprint space used for SPXY contains missing/non-numeric "
            f"values in {source_name}: {missing_values[:20]}"
        )
    y = pd.to_numeric(frame[target_column], errors="coerce")
    if y.isna().any():
        raise ValueError(f"Target column contains missing/non-numeric values in {source_name}")
    return x, y, split_features


def validate_model_features(features: list[str], file_name: str) -> list[str]:
    """Ensure a non-PubChem model cannot accidentally tune PubchemFP columns."""
    uses_pubchem = "pubchemfp" in clean_text(file_name).lower()
    if not uses_pubchem:
        invalid = [
            feature for feature in features
            if clean_text(feature).lower().startswith("pubchemfp")
        ]
        if invalid:
            raise ValueError(
                f"The model '{file_name}' does not contain pubchemfp, but its "
                f"summary selected PubchemFP columns: {invalid[:20]}"
            )
    return features


def infer_spxy_metric(file_name: str, explicit_metric: str | None) -> str:
    """Infer SPXY metric from file_name unless the user overrides it."""
    if explicit_metric:
        return clean_text(explicit_metric)

    normalized_name = f"_{clean_text(file_name).lower()}_"
    if "_cnt_" in normalized_name:
        return "tanimoto_cnt"
    if "_bin_" in normalized_name:
        return "jaccard"

    raise ValueError(
        f"Cannot infer SPXY metric from file_name '{file_name}'. "
        "The name must contain '_cnt_' or '_bin_', or use --spxy-metric manually."
    )


def split_with_spxy(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: int | float,
    metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Apply the project's SPXY/Kennard-Stone split.

    split_postprocessing.py expects y as a one-column DataFrame because it uses
    two-dimensional ``iloc`` indexing internally. The public result is
    converted back to Series for the rest of this script.
    """
    y_frame = y.to_frame(name=y.name or "target")
    x_train, x_test, y_train, y_test = spxy_kennardstone(
        x,
        y_frame,
        test_size=test_size,
        metric=metric,
    )
    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.iloc[:, 0]
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0]
    return x_train, x_test, y_train, y_test


def make_cv_indices(y: pd.Series, n_splits: int, random_state: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build CV indices using main_run's stratified-by-y-bin convention."""
    y_series = pd.Series(np.asarray(y).ravel()).reset_index(drop=True)
    try:
        q = min(3, max(2, y_series.nunique()))
        labels = pd.qcut(y_series, q=q, labels=False, duplicates="drop")
        counts = labels.value_counts()
        if labels.nunique() >= 2 and counts.min() >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            return list(splitter.split(np.zeros(len(y_series)), labels))
    except (ValueError, TypeError):
        pass

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(np.zeros(len(y_series)), y_series))


def base_regressor_from_main_run(name: str, random_state: int) -> RegressorMixin:
    """Clone the exact base regressor declared in main_run.py.

    The tuning stage changes only hyperparameters listed in the search space;
    the estimator family and all unsearched constructor parameters come from
    ``REGRESSORS_CORE``. Lasso is retained as a compatibility fallback because
    it appears in some historical summaries but is not currently in the
    supplied REGRESSORS_CORE list.
    """
    canonical = canonical_regressor_name(name)
    for core_name, estimator in REGRESSORS_CORE:
        if canonical_regressor_name(core_name) == canonical:
            cloned = clone(estimator)
            params = cloned.get_params(deep=False)
            if "random_state" in params:
                cloned.set_params(random_state=random_state)
            # Keep each estimator single-threaded; outer parallelism is
            # controlled by RandomizedSearchCV --n-jobs.
            if "n_jobs" in params:
                cloned.set_params(n_jobs=1)
            return cloned

    if canonical == "Lasso":
        return Lasso(max_iter=50_000, random_state=random_state)

    raise ValueError(
        f"Regressor '{name}' was not found in main_run.REGRESSORS_CORE. "
        f"Supported project regressors: {[item[0] for item in REGRESSORS_CORE]}"
    )


def make_regressor(name: str, random_state: int) -> tuple[RegressorMixin, dict[str, Any], bool]:
    """Return the project base estimator, search space, and scaling flag."""
    name = canonical_regressor_name(name)
    estimator = base_regressor_from_main_run(name, random_state)

    if name == "ElasticNet":
        space = {
            "regressor__alpha": loguniform(1e-6, 1e2),
            "regressor__l1_ratio": uniform(0.0, 1.0),
            "regressor__selection": ["cyclic", "random"],
            "regressor__tol": loguniform(1e-6, 1e-2),
        }
        return estimator, space, True

    if name == "Ridge":
        space = {
            "regressor__alpha": loguniform(1e-7, 1e4),
            "regressor__solver": ["auto", "svd", "cholesky", "lsqr", "sag", "saga"],
            "regressor__tol": loguniform(1e-6, 1e-2),
        }
        return estimator, space, True

    if name == "Lasso":
        space = {
            "regressor__alpha": loguniform(1e-7, 1e2),
            "regressor__selection": ["cyclic", "random"],
            "regressor__tol": loguniform(1e-6, 1e-2),
        }
        return estimator, space, True

    if name == "LinearSVR":
        space = {
            "regressor__C": loguniform(1e-4, 1e3),
            "regressor__epsilon": loguniform(1e-5, 5e-1),
            "regressor__loss": ["epsilon_insensitive", "squared_epsilon_insensitive"],
            "regressor__tol": loguniform(1e-6, 1e-2),
        }
        return estimator, space, True

    if name == "SVR_RBF":
        space = {
            "regressor__C": loguniform(1e-3, 1e4),
            "regressor__gamma": loguniform(1e-6, 1e1),
            "regressor__epsilon": loguniform(1e-5, 5e-1),
            "regressor__tol": loguniform(1e-5, 1e-2),
        }
        return estimator, space, True

    if name == "KNeighbors":
        space = {
            "regressor__n_neighbors": randint(2, 21),
            "regressor__weights": ["uniform", "distance"],
            "regressor__p": [1, 2],
            "regressor__leaf_size": randint(10, 61),
        }
        return estimator, space, True

    if name in {"RandomForest", "ExtraTrees"}:
        space = {
            "regressor__n_estimators": randint(200, 1201),
            "regressor__max_depth": [None, 3, 4, 5, 8, 12, 20],
            "regressor__min_samples_split": randint(2, 13),
            "regressor__min_samples_leaf": randint(1, 9),
            "regressor__max_features": [1.0, "sqrt", "log2", 0.3, 0.5, 0.7],
            "regressor__bootstrap": [True, False],
        }
        return estimator, space, False

    if name == "GradientBoosting":
        space = {
            "regressor__n_estimators": randint(50, 801),
            "regressor__learning_rate": loguniform(5e-3, 3e-1),
            "regressor__max_depth": randint(1, 6),
            "regressor__min_samples_split": randint(2, 13),
            "regressor__min_samples_leaf": randint(1, 9),
            "regressor__subsample": uniform(0.6, 0.4),
            "regressor__max_features": [None, "sqrt", "log2", 0.5, 0.8],
            "regressor__loss": ["squared_error", "huber", "absolute_error"],
        }
        return estimator, space, False

    if name == "HistGradientBoosting":
        space = {
            "regressor__learning_rate": loguniform(5e-3, 3e-1),
            "regressor__max_iter": randint(50, 801),
            "regressor__max_leaf_nodes": randint(5, 64),
            "regressor__max_depth": [None, 2, 3, 5, 8, 12],
            "regressor__min_samples_leaf": randint(2, 21),
            "regressor__l2_regularization": loguniform(1e-8, 1e2),
        }
        return estimator, space, False

    if name == "GaussianProcess":
        base_kernel = estimator.kernel
        kernels = [
            base_kernel,
            1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-2),
            1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2),
            1.0 * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-2),
            1.0 * RationalQuadratic(length_scale=1.0, alpha=1.0) + WhiteKernel(noise_level=1e-2),
        ]
        space = {
            "regressor__kernel": kernels,
            "regressor__alpha": loguniform(1e-10, 1e-1),
            "regressor__normalize_y": [True, False],
        }
        return estimator, space, True

    raise ValueError(
        f"Unsupported regressor '{name}'. Supported regressors: {sorted(SUPPORTED_REGRESSORS)}"
    )


def make_pipeline(name: str, random_state: int) -> tuple[Pipeline, dict[str, Any]]:
    regressor, space, scale = make_regressor(name, random_state)
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("regressor", regressor))
    return Pipeline(steps), space


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    result = spearmanr(y_true, y_pred, nan_policy="omit")
    value = result.statistic if hasattr(result, "statistic") else result[0]
    return float(value) if np.isfinite(value) else float("nan")


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": safe_spearman(y_true, y_pred),
    }


def make_search(
    pipeline: Pipeline,
    space: dict[str, Any],
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int,
    random_state: int,
    n_jobs: int,
) -> RandomizedSearchCV:
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
    }
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=space,
        n_iter=n_iter,
        scoring=scoring,
        refit="r2",
        cv=inner_splits,
        random_state=random_state,
        n_jobs=n_jobs,
        return_train_score=True,
        error_score=np.nan,
        verbose=0,
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "get_params"):
        return repr(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def tune_candidate(
    candidate: Candidate,
    manifest_row: pd.Series | None,
    manifest_dir: Path | None,
    results_dir: Path | None,
    output_dir: Path,
    global_target_column: str | None,
    feature_frequency_min: float,
    split_column: str | None,
    train_label: str,
    test_label: str,
    test_size: float,
    spxy_metric: str | None,
    outer_folds: int,
    inner_folds: int,
    n_iter: int,
    random_state: int,
    n_jobs: int,
    evaluate_test: bool,
) -> dict[str, Any]:
    model_dir = output_dir / "models"
    details_dir = output_dir / "details"
    cv_results_dir = output_dir / "search_results"
    model_dir.mkdir(parents=True, exist_ok=True)
    details_dir.mkdir(parents=True, exist_ok=True)
    cv_results_dir.mkdir(parents=True, exist_ok=True)

    test_path = None
    test_frame: pd.DataFrame | None = None
    if manifest_row is not None:
        if manifest_dir is None:
            raise ValueError("manifest_dir is required when a manifest row is used")
        train_path = resolve_path(manifest_row["train_file"], manifest_dir)
        features_path = resolve_path(manifest_row["features_file"], manifest_dir)
        if clean_text(manifest_row.get("test_file", "")):
            test_path = resolve_path(manifest_row["test_file"], manifest_dir)
        row_target = clean_text(manifest_row.get("target_column", ""))
        target_column = row_target or global_target_column
        features = load_features(features_path)
        train = load_dataset(train_path)
        if test_path is not None:
            test_frame = load_dataset(test_path)
    else:
        if results_dir is None:
            raise ValueError("results_dir is required when no manifest is used")
        selector = clean_text(candidate.ranking_row.get("selector_from_filename", ""))
        summary_row, _, summary_path = read_summary_for_candidate(
            file_name=candidate.file_name,
            regressor=candidate.regressor,
            results_dir=results_dir,
            selector=selector,
        )
        features = features_from_summary_row(summary_row, feature_frequency_min)
        features_path = summary_path
        train_path = base_path_for(candidate.file_name, selector, results_dir)
        target_column = global_target_column or "pKi_value"
        train = load_dataset(train_path)

    if not target_column:
        raise ValueError(f"No target column defined for {candidate.model_key}")
    features = validate_model_features(features, candidate.file_name)

    x_test: pd.DataFrame | None = None
    y_test: pd.Series | None = None
    test_source = str(test_path) if test_path is not None else str(train_path)

    # Automatic mode receives one XLSX containing all molecules. When no
    # explicit train/test label is available, reproduce main_run.py's
    # SPXY/Kennard-Stone split instead of using train_test_split.
    if manifest_row is None and split_column and split_column in train.columns:
        train_mask = train[split_column].map(clean_text).str.lower() == train_label.lower()
        test_mask = train[split_column].map(clean_text).str.lower() == test_label.lower()
        if not train_mask.any() or not test_mask.any():
            raise ValueError(
                f"Column '{split_column}' does not contain both labels "
                f"'{train_label}' and '{test_label}' in {train_path}"
            )
        train_frame = train.loc[train_mask].copy()
        test_frame = train.loc[test_mask].copy()
        x_train, y_train = prepare_xy(train_frame, features, target_column, str(train_path))
        x_test, y_test = prepare_xy(test_frame, features, target_column, str(train_path))
        split_method = "explicit_split_column"
        split_metric = "not_used"
    elif manifest_row is None and test_frame is None:
        # Important: construct SPXY from every eligible fingerprint in the
        # representation, not from the already-selected model features.
        # This reproduces the original model-building split before feature
        # selection. Only after the split do we restrict X to `features`.
        x_split, y_split, _split_features = prepare_split_xy(
            frame=train,
            target_column=target_column,
            file_name=candidate.file_name,
            source_name=str(train_path),
        )
        if test_size <= 0 or test_size >= 1:
            raise ValueError(
                f"Invalid --test-size={test_size}; SPXY expects a fraction strictly between 0 and 1"
            )
        split_metric = infer_spxy_metric(candidate.file_name, spxy_metric)
        x_train_split, x_test_split, _, _ = split_with_spxy(
            x_split,
            y_split,
            test_size=test_size,
            metric=split_metric,
        )
        train_frame = train.loc[x_train_split.index].copy()
        test_frame = train.loc[x_test_split.index].copy()
        x_train, y_train = prepare_xy(train_frame, features, target_column, str(train_path))
        x_test, y_test = prepare_xy(test_frame, features, target_column, str(train_path))
        split_method = "spxy_kennardstone"
        test_source = "SPXY split from base table"
    else:
        x_train, y_train = prepare_xy(train, features, target_column, str(train_path))
        split_method = "manifest_train_file"
        split_metric = "not_used"
        if test_frame is not None:
            x_test, y_test = prepare_xy(test_frame, features, target_column, str(test_path))

    if len(x_train) < outer_folds * 2:
        raise ValueError(
            f"Only {len(x_train)} training rows for {candidate.model_key}; "
            f"cannot safely use {outer_folds} outer folds."
        )

    outer_splits = make_cv_indices(y_train, outer_folds, random_state)
    oof_pred = np.full(len(x_train), np.nan, dtype=float)
    fold_rows: list[dict[str, Any]] = []

    for outer_fold, (fit_idx, valid_idx) in enumerate(outer_splits, start=1):
        pipeline, space = make_pipeline(candidate.regressor, random_state)
        inner_splits = make_cv_indices(
            y_train.iloc[fit_idx],
            inner_folds,
            random_state,
        )
        search = make_search(
            pipeline=pipeline,
            space=space,
            inner_splits=inner_splits,
            n_iter=n_iter,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        search.fit(x_train.iloc[fit_idx], y_train.iloc[fit_idx])
        predictions = search.predict(x_train.iloc[valid_idx])
        oof_pred[valid_idx] = predictions
        metrics = metric_row(y_train.iloc[valid_idx].to_numpy(), predictions)
        fold_rows.append(
            {
                "candidate_rank": candidate.rank,
                "model_key": candidate.model_key,
                "outer_fold": outer_fold,
                "n_fit": len(fit_idx),
                "n_valid": len(valid_idx),
                **{f"outer_{key}": value for key, value in metrics.items()},
                "inner_best_r2": float(search.best_score_),
                "best_params": json.dumps(json_safe(search.best_params_), sort_keys=True),
            }
        )

    if np.isnan(oof_pred).any():
        raise RuntimeError(f"OOF predictions are incomplete for {candidate.model_key}")

    oof_metrics = metric_row(y_train.to_numpy(), oof_pred)
    fold_frame = pd.DataFrame(fold_rows)

    final_pipeline, final_space = make_pipeline(candidate.regressor, random_state)
    final_inner_splits = make_cv_indices(y_train, inner_folds, random_state)
    final_search = make_search(
        pipeline=final_pipeline,
        space=final_space,
        inner_splits=final_inner_splits,
        n_iter=n_iter,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    final_search.fit(x_train, y_train)
    final_train_pred = final_search.predict(x_train)
    train_metrics = metric_row(y_train.to_numpy(), final_train_pred)

    cv_results = pd.DataFrame(final_search.cv_results_)
    cv_results.to_csv(cv_results_dir / f"{candidate.slug}.csv", index=False)

    model_path = model_dir / f"{candidate.slug}.joblib"
    joblib.dump(
        {
            "pipeline": final_search.best_estimator_,
            "features": features,
            "target_column": target_column,
            "model_key": candidate.model_key,
            "best_params": final_search.best_params_,
            "ranking_row": candidate.ranking_row,
        },
        model_path,
    )

    result: dict[str, Any] = {
        "candidate_rank": candidate.rank,
        "file_name": candidate.file_name,
        "Regressor": candidate.regressor,
        "model_key": candidate.model_key,
        "n_train": len(x_train),
        "n_test_available": len(x_test) if x_test is not None else 0,
        "n_features_fixed": len(features),
        "split_method": split_method,
        "spxy_metric": split_metric,
        "original_Q2cv": candidate.ranking_row.get("Q^2cv"),
        "original_sdQ2cv": candidate.ranking_row.get("sdQ^2cv"),
        "tuned_outer_Q2": oof_metrics["r2"],
        "tuned_outer_RMSE": oof_metrics["rmse"],
        "tuned_outer_MAE": oof_metrics["mae"],
        "tuned_outer_Spearman": oof_metrics["spearman"],
        "tuned_sd_fold_R2": float(fold_frame["outer_r2"].std(ddof=1)),
        "tuned_mean_fold_R2": float(fold_frame["outer_r2"].mean()),
        "tuned_train_R2": train_metrics["r2"],
        "tuned_train_RMSE": train_metrics["rmse"],
        "tuned_train_MAE": train_metrics["mae"],
        "tuned_train_Spearman": train_metrics["spearman"],
        "tuned_train_outer_gap": train_metrics["r2"] - oof_metrics["r2"],
        "final_inner_best_R2": float(final_search.best_score_),
        "best_params": json.dumps(json_safe(final_search.best_params_), sort_keys=True),
        "model_path": str(model_path),
        "features_file": str(features_path),
        "train_file": str(train_path),
    }

    if evaluate_test:
        if x_test is None or y_test is None:
            raise ValueError(f"No test data available for {candidate.model_key}")
        test_predictions = final_search.predict(x_test)
        test_metrics = metric_row(y_test.to_numpy(), test_predictions)
        test_y_real = y_test.to_numpy(dtype=float)
        test_y_pred = np.asarray(test_predictions, dtype=float)
        test_squared_errors = np.square(test_y_real - test_y_pred)

        train_y_real = y_train.to_numpy(dtype=float)
        train_y_pred = np.asarray(final_train_pred, dtype=float)

        result.update(
            {
                "n_test": len(x_test),
                "test_R2": test_metrics["r2"],
                "test_RMSE": test_metrics["rmse"],
                "test_MAE": test_metrics["mae"],
                "test_Spearman": test_metrics["spearman"],
                "test_elements": test_elements_from_frame(x_test),
                "test_y_real": test_y_real.tolist(),
                "test_y_pred": test_y_pred.tolist(),
                "test_squared_errors": test_squared_errors.tolist(),
                "train_elements": test_elements_from_frame(x_train),
                "train_y_real": train_y_real.tolist(),
                "train_y_pred": train_y_pred.tolist(),
                "test_file": test_source,
            }
        )

    fold_frame.to_csv(details_dir / f"{candidate.slug}__outer_folds.csv", index=False)
    payload = {
        "summary": json_safe(result),
        "fixed_features": features,
        "outer_folds": json_safe(fold_rows),
        "final_best_params": json_safe(final_search.best_params_),
    }
    (details_dir / f"{candidate.slug}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def write_summary(results: list[dict[str, Any]], output_dir: Path) -> pd.DataFrame:
    frame = pd.DataFrame(results)
    if frame.empty:
        return frame
    sort_columns = [
        "tuned_outer_Q2",
        "tuned_sd_fold_R2",
        "tuned_train_outer_gap",
        "tuned_outer_RMSE",
        "tuned_outer_MAE",
        "tuned_outer_Spearman",
        "n_features_fixed",
    ]
    ascending = [False, True, True, True, True, False, True]
    available = [(column, order) for column, order in zip(sort_columns, ascending) if column in frame.columns]
    frame = frame.sort_values(
        [column for column, _ in available],
        ascending=[order for _, order in available],
        kind="mergesort",
    ).reset_index(drop=True)
    frame.insert(0, "tuned_rank", np.arange(1, len(frame) + 1))
    frame.to_csv(output_dir / "tuning_summary.csv", index=False)
    return frame


def main() -> int:
    args = parse_args()
    if args.top_n < 1 or args.n_iter < 1:
        raise ValueError("--top-n and --n-iter must be positive")
    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("--outer-folds and --inner-folds must be at least 2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranking = read_table(args.ranking.resolve())
    if args.site is not None:
        if "site" not in ranking.columns:
            raise ValueError("--site was supplied, but the ranking table has no 'site' column")
        ranking = ranking[ranking["site"].map(clean_text) == clean_text(args.site)].copy()
        if ranking.empty:
            raise ValueError(f"No rows found for site '{args.site}'")
    if args.results_dir is not None and "Q^2cv" not in ranking.columns:
        ranking = enrich_ranking_from_summaries(ranking, args.results_dir.resolve())
    candidates, selected_table = select_candidates(
        ranking=ranking,
        top_n=args.top_n,
        max_per_file=args.max_per_file,
        min_q2=args.min_q2,
        min_spearman=args.min_spearman,
    )

    if args.only_ranks:
        requested = {int(value.strip()) for value in args.only_ranks.split(",") if value.strip()}
        candidates = [candidate for candidate in candidates if candidate.rank in requested]
        if not candidates:
            raise ValueError("--only-ranks did not match any selected candidate")

    selected_table.to_csv(args.output_dir / "selected_candidates.csv", index=False)
    manifest_index: dict[str, pd.Series] = {}
    manifest_dir: Path | None = None
    results_dir: Path | None = None
    if args.manifest is not None:
        manifest = read_manifest(args.manifest.resolve())
        manifest_dir = args.manifest.resolve().parent
        manifest_index = {
            f"{row['file_name']}::{row['Regressor']}": row
            for _, row in manifest.iterrows()
        }
        missing_keys = [candidate.model_key for candidate in candidates if candidate.model_key not in manifest_index]
        if missing_keys:
            raise ValueError(
                "Manifest does not contain all selected candidates. Missing keys:\n  - "
                + "\n  - ".join(missing_keys)
            )
    else:
        results_dir = args.results_dir.resolve()

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for candidate in candidates:
        detail_path = args.output_dir / "details" / f"{candidate.slug}.json"
        if args.resume and detail_path.exists():
            payload = json.loads(detail_path.read_text(encoding="utf-8"))
            existing_summary = payload.get("summary", {})
            # A previous run without --evaluate-test does not contain the
            # test indices. Re-run that candidate when test evaluation is
            # requested so --resume cannot silently preserve an incomplete
            # summary.
            required_eval_columns = {
                "test_elements",
                "test_y_real",
                "test_y_pred",
                "test_squared_errors",
                "train_elements",
                "train_y_real",
                "train_y_pred",
            }
            has_complete_eval = required_eval_columns.issubset(existing_summary)
            if not args.evaluate_test or has_complete_eval:
                results.append(existing_summary)
                print(f"[resume] rank={candidate.rank} {candidate.model_key}", flush=True)
                continue
            print(
                f"[resume-skip] rank={candidate.rank} {candidate.model_key}: "
                "existing result has no test evaluation",
                flush=True,
            )

        print(f"[tuning] rank={candidate.rank} {candidate.model_key}", flush=True)
        try:
            result = tune_candidate(
                candidate=candidate,
                manifest_row=manifest_index.get(candidate.model_key),
                manifest_dir=manifest_dir,
                results_dir=results_dir,
                output_dir=args.output_dir,
                global_target_column=args.target_column,
                feature_frequency_min=args.feature_frequency_min,
                split_column=args.split_column,
                train_label=args.train_label,
                test_label=args.test_label,
                test_size=args.test_size,
                spxy_metric=args.spxy_metric,
                outer_folds=args.outer_folds,
                inner_folds=args.inner_folds,
                n_iter=args.n_iter,
                random_state=args.random_state,
                n_jobs=args.n_jobs,
                evaluate_test=args.evaluate_test,
            )
            results.append(result)
            write_summary(results, args.output_dir)
        except Exception as exc:  # keep remaining candidates running
            error = {
                "candidate_rank": candidate.rank,
                "model_key": candidate.model_key,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            errors.append(error)
            print(f"[error] {candidate.model_key}: {exc}", file=sys.stderr, flush=True)
            (args.output_dir / "errors.json").write_text(
                json.dumps(errors, indent=2), encoding="utf-8"
            )

    final_summary = write_summary(results, args.output_dir)
    if errors:
        print(f"Completed with {len(errors)} candidate error(s). See errors.json.", file=sys.stderr)
    print(f"Completed {len(final_summary)} candidate(s). Summary: {args.output_dir / 'tuning_summary.csv'}")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
