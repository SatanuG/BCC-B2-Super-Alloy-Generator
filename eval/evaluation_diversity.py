import json
import random
import re

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.conversions import StrToComposition
from scipy.spatial.distance import cdist

from load_data import load_all_csv
import conversion_utilities
from preprocess_baseline_cifs import (
    load_cif_baselines,
    load_api_baselines,
    load_random_search,
)
import eval_util


random.seed(1234)

FID_CUTOFFS = {
    "mp20": 5.0,
}

NOVELTY_CUTOFFS = {
    "mp20": 2.0,
}


def featurize_composition(df: pd.DataFrame) -> pd.DataFrame:
    """Featurize BCC/B2 outputs into MAGPIE composition features."""
    stoic_master_composition = []
    for _, row in df.iterrows():
        try:
            master_composition = conversion_utilities.compute_master_composition(
                row["bcc"], row["b2"], row["b2_volume"]
            )
            stoic_master_composition.append(master_composition)
        except Exception:
            stoic_master_composition.append(None)

    df["formula"] = stoic_master_composition
    df.dropna(inplace=True)

    str_comp = StrToComposition(target_col_id="composition")
    bg_data_comp = str_comp.featurize_dataframe(
        df, col_id="formula", ignore_errors=True
    )
    print(bg_data_comp.head(2))

    featurizer = ElementProperty.from_preset("magpie", impute_nan=True)
    bg_data_featurized = featurizer.featurize_dataframe(
        bg_data_comp,
        col_id="composition",
        ignore_errors=True,
    )
    bg_data_featurized.drop(columns=bg_data_comp.columns, inplace=True)
    print(bg_data_featurized.columns)

    return bg_data_featurized


def calculate_fidelity(
    df: pd.DataFrame,
    gt_df: pd.DataFrame,
    cutoff: float,
) -> dict:
    """Compute coverage/precision and average minimum distances in feature space."""
    comp_scaler = eval_util.StandardScaler(
        means=eval_util.CompScalerMeans,
        stds=eval_util.CompScalerStds,
        replace_nan_token=0,
    )

    X = df.copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="any")
    X = X.to_numpy(dtype=float)
    print(f"After converting X to numpy float - X dtype: {X.dtype}, shape: {X.shape}")

    X_gt = gt_df.copy()
    X_gt = X_gt.apply(pd.to_numeric, errors="coerce")
    X_gt = X_gt.dropna(axis=1, how="any")
    X_gt = X_gt.to_numpy(dtype=float)
    print(
        f"After converting X_gt to numpy float - X_gt dtype: {X_gt.dtype}, shape: {X_gt.shape}"
    )

    try:
        X = comp_scaler.transform(X).astype(np.float64)
        X_gt = comp_scaler.transform(X_gt).astype(np.float64)
    except Exception as e:
        print(f"CompScaler failure: {e}")

    assert X.shape[1] == X_gt.shape[1], "Feature dimension mismatch!"

    dist_matrix = cdist(X, X_gt)
    recall_dist = dist_matrix.min(axis=0)
    precision_dist = dist_matrix.min(axis=1)

    cov_recall = np.mean(recall_dist <= cutoff)
    cov_precision = np.mean(precision_dist <= cutoff)

    return {
        "comp_cov_recall": cov_recall,
        "comp_cov_precision": cov_precision,
        "amcd_recall": np.mean(recall_dist),
        "amcd_precision": np.mean(precision_dist),
    }


def calculate_novelty(
    df: pd.DataFrame,
    gt_df: pd.DataFrame,
    cutoff: float,
) -> dict:
    """Compute novelty of generated points relative to known data."""
    comp_scaler = eval_util.StandardScaler(
        means=eval_util.CompScalerMeans,
        stds=eval_util.CompScalerStds,
    )

    X = df.copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="any")
    X = X.to_numpy(dtype=float)
    X = comp_scaler.transform(X).astype(np.float64)

    X_gt = gt_df.copy()
    X_gt = X_gt.apply(pd.to_numeric, errors="coerce")
    X_gt = X_gt.dropna(axis=1, how="any")
    X_gt = X_gt.to_numpy(dtype=float)
    X_gt = comp_scaler.transform(X_gt).astype(np.float64)

    assert X.shape[1] == X_gt.shape[1], "Feature dimension mismatch!"

    dist_matrix = cdist(X, X_gt)
    min_dist = dist_matrix.min(axis=1)

    novelty_score = np.mean(min_dist > cutoff)

    return {
        "comp_novelty": novelty_score,
        "avg_min_distance_to_gt": np.mean(min_dist),
    }


def load_gt_fidelity() -> pd.DataFrame:
    """Load and featurize ground-truth alloys for fidelity metrics."""
    df_gt = pd.read_csv("data/materials_alloys.csv")

    str_comp = StrToComposition(target_col_id="composition")
    bg_data_comp = str_comp.featurize_dataframe(
        df_gt,
        col_id="formula",
        ignore_errors=True,
    )
    print(bg_data_comp.head(2))

    featurizer = ElementProperty.from_preset("magpie")
    bg_data_featurized = featurizer.featurize_dataframe(
        bg_data_comp,
        col_id="composition",
        ignore_errors=True,
    )
    bg_data_featurized.drop(columns=bg_data_comp.columns, inplace=True)
    print(bg_data_featurized.head(2))

    return bg_data_featurized


def load_gt_nov() -> pd.DataFrame:
    """Load and featurize training data for coverage/novelty metrics."""
    filepath = "data/sft_data/processed/combined_pairs.json"
    with open(filepath, "r") as f:
        data = json.load(f)

    training_data = []
    input_compositions = list(data.values())
    for ip in input_compositions:
        bcc_match = re.search(r"<BCC>(.*?)</BCC>", ip)
        b2_match = re.search(r"<B2>(.*?)</B2>", ip)
        volume_match = re.search(r"<B2 Volume>(.*?)</B2 Volume>", ip)

        bcc = bcc_match.group(1) if bcc_match else None
        b2 = b2_match.group(1) if b2_match else None
        volume = float(volume_match.group(1)) if volume_match else None

        alloy_comp = conversion_utilities.compute_master_composition(bcc, b2, volume)
        training_data.append(alloy_comp)

    df_gt = pd.DataFrame({"formula": training_data})

    str_comp = StrToComposition(target_col_id="composition")
    bg_data_comp = str_comp.featurize_dataframe(
        df_gt, col_id="formula", ignore_errors=True
    )
    print(bg_data_comp.head(2))

    featurizer = ElementProperty.from_preset("magpie")
    bg_data_featurized = featurizer.featurize_dataframe(
        bg_data_comp,
        col_id="composition",
        ignore_errors=True,
    )
    bg_data_featurized.drop(columns=bg_data_comp.columns, inplace=True)
    print(bg_data_featurized.head(2))

    return bg_data_featurized


def get_diversity(path: str) -> dict:
    """Compute diversity and novelty metrics for multiple models."""
    model_names = [
        "gemma",
        "llama",
        "olmo",
        "gemma_dpo",
        "llama_dpo",
        "olmo_dpo",
    ]
    diversity = {}

    gt_df_mp20 = load_gt_fidelity()
    df_train = load_gt_nov()

    diversity["train"] = calculate_fidelity(
        df_train, df_train, cutoff=FID_CUTOFFS["mp20"]
    )
    novelty_metrics = calculate_novelty(
        df_train,
        gt_df_mp20,
        cutoff=NOVELTY_CUTOFFS["mp20"],
    )
    diversity["train"].update(novelty_metrics)

    random_df = load_random_search()
    diversity["random"] = calculate_fidelity(
        random_df,
        df_train,
        cutoff=FID_CUTOFFS["mp20"],
    )
    novelty_metrics = calculate_novelty(
        random_df,
        gt_df_mp20,
        cutoff=FID_CUTOFFS["mp20"],
    )
    diversity["random"].update(novelty_metrics)

    model_feature_dict = load_cif_baselines()
    for model_name, feature in model_feature_dict.items():
        print(model_name)
        print("-" * 40)
        diversity[model_name] = calculate_fidelity(
            feature,
            df_train,
            cutoff=FID_CUTOFFS["mp20"],
        )
        novelty_metrics = calculate_novelty(
            feature,
            gt_df_mp20,
            cutoff=NOVELTY_CUTOFFS["mp20"],
        )
        diversity[model_name].update(novelty_metrics)

    api_model_dict = load_api_baselines()
    for model_name, feature in api_model_dict.items():
        print(model_name)
        print("-" * 40)
        diversity[model_name] = calculate_fidelity(
            feature,
            df_train,
            cutoff=FID_CUTOFFS["mp20"],
        )
        novelty_metrics = calculate_novelty(
            feature,
            gt_df_mp20,
            cutoff=NOVELTY_CUTOFFS["mp20"],
        )
        diversity[model_name].update(novelty_metrics)

    for model in model_names:
        all_csvs = load_all_csv(f"{path}{model}/")
        df = all_csvs[model]
        feat_df = featurize_composition(df)

        diversity_metrics = calculate_fidelity(
            feat_df,
            df_train,
            cutoff=FID_CUTOFFS["mp20"],
        )
        diversity[model] = diversity_metrics
        novelty_metrics = calculate_novelty(
            feat_df,
            gt_df_mp20,
            cutoff=NOVELTY_CUTOFFS["mp20"],
        )
        diversity[model].update(novelty_metrics)

    return diversity


if __name__ == "__main__":
    base_path = "data/reward_function_op/"

    diversity_metrics = get_diversity(base_path)

    output_file = "diversity_metrics.json"
    with open(output_file, "w") as f:
        json.dump(diversity_metrics, f, indent=4)

    print(f"Diversity metrics saved to {output_file}")
