import os
import sys
import re
from collections import Counter
from typing import Iterable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import pandas as pd
from pymatgen.core import Composition

from prompts import tchea_elements
from load_data import load_all_csv


current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)

allowed_elements = list(set(tchea_elements))
zero_element_counts = {element: 0 for element in allowed_elements}


def parse_composition(compstr: str):
    """Parse composition string into counts, element set, and reduced formula."""
    try:
        compstr = compstr[0].upper() + compstr[1:]
        compstr = re.sub(r"[^A-Za-z()0-9]", "", compstr)
        comp = Composition(compstr)
        counts = {element.symbol: value for element, value in comp.items()}

        return {
            "element_counts": counts,
            "elements": set(counts.keys()),
            "normalized": comp.reduced_formula,
        }
    except Exception:
        print("Could not parse:", compstr)


def parse_bcc_and_b2(df: pd.DataFrame, suffix: str = "") -> None:
    """Add parsed BCC/B2 composition info and derived columns to a DataFrame."""
    bcc_columns = df.apply(
        lambda row: parse_composition(row["BCC" + suffix]),
        axis=1,
        result_type="expand",
    )
    bcc_columns.dropna(inplace=True)
    for col in bcc_columns.columns:
        df["BCC_" + col] = bcc_columns[col]

    b2_columns = df.apply(
        lambda row: parse_composition(row["B2" + suffix]),
        axis=1,
        result_type="expand",
    )
    b2_columns.dropna(inplace=True)
    for col in b2_columns.columns:
        df["B2_" + col] = b2_columns[col]

    rows_to_drop = []
    for i, row in df.iterrows():
        if isinstance(row["BCC_elements"], float) or isinstance(
            row["B2_elements"], float
        ):
            rows_to_drop.append(i)
    df.drop(rows_to_drop, inplace=True)

    df["pair_elements"] = df.apply(
        lambda row: row["BCC_elements"].union(row["B2_elements"]),
        axis=1,
    )

    if "B2_Volume_Input" in df:
        df["B2 Volume"] = df["B2_Volume_Input"]
    elif "b2_volume" in df:
        df["B2 Volume"] = df["b2_volume"]


def extract_tuple_from_prompt(prompt: str):
    """Extract BCC, B2, and B2 volume values from a tagged prompt string."""
    bcc_pattern = r"<BCC>(.+)</BCC>"
    b2_pattern = r"<B2>(.+)</B2>"
    vol_pattern = r"<B2[ _]Volume>(.+)</B2[ _]Volume>"
    try:
        bcc = re.findall(bcc_pattern, prompt)[-1]
        b2 = re.findall(b2_pattern, prompt)[-1]
        vol = re.findall(vol_pattern, prompt)[-1]
        return {"BCC": bcc, "B2": b2, "B2 Volume": float(vol)}
    except Exception:
        print("Could not extract composition from prompt:", prompt)
        raise


def load_all_results():
    """Load all model outputs and training data and parse compositions."""
    trained_models = ["gemma", "llama", "olmo", "gemma_dpo", "llama_dpo", "olmo_dpo"]
    api_models = {
        "GPT-4.1": "output_gpt_4-1_fewshot.csv",
        "GPT-O3": "output_gpt_o3_fewshot.csv",
        "Gemini-2.5": "output_gemini_fewshot.csv",
        "Gemini-2.5-DSPy": "prompt_optimized_gemini.csv",
    }
    data_dict = {}

    trained_model_path = "data/reward_function_op/"
    for model in trained_models:
        trained_generations = load_all_csv(f"{trained_model_path}{model}/")
        data_dict[model] = trained_generations[model]

    api_model_path = "data/baselines/"
    for model_name, filename in api_models.items():
        df = pd.read_csv(os.path.join(api_model_path, filename))
        data_dict[model_name] = df

    sft_train_df = pd.read_json(
        "data/sft_data/processed/combined_pairs.json",
        orient="index",
    )
    sft_train_df.rename(columns={0: "prompt"}, inplace=True)
    new_columns = sft_train_df.apply(
        lambda row: extract_tuple_from_prompt(row["prompt"]),
        axis=1,
        result_type="expand",
    )
    sft_train_df = pd.concat([sft_train_df, new_columns], axis=1)
    data_dict["SFT train data"] = sft_train_df

    for model_name, df in data_dict.items():
        print(model_name)
        if "bcc" in df.columns and "b2" in df.columns:
            df.rename(columns={"bcc": "BCC", "b2": "B2"}, inplace=True)
        parse_bcc_and_b2(df, suffix="")

    return data_dict


def get_element_frequencies(
    output_df: pd.DataFrame,
    element_list: Optional[Sequence[str]] = None,
) -> pd.Series:
    """Compute per-element frequency of appearance across BCC and B2."""
    element_occurrence_df = output_df.apply(
        lambda row: {
            **zero_element_counts,
            **row["BCC_element_counts"],
            **row["B2_element_counts"],
        },
        axis=1,
        result_type="expand",
    ).fillna(0)
    if element_list is not None:
        element_occurrence_df = element_occurrence_df[element_list]
    element_frequencies = (element_occurrence_df > 0).mean(axis=0)
    return element_frequencies


def plot_grouped_elements(
    df: pd.DataFrame,
    models: Sequence[str],
    elements: Optional[Sequence[str]] = None,
    *,
    title: Optional[str] = None,
    ylabel: str = "Frequency",
    xlabel: str = "Individual Elements",
    ylim: Optional[tuple] = (0, 1.05),
    bar_label_fmt: Optional[str] = None,
    fig_width: float = 12,
    fig_height: float = 4,
    rotate_xticks: int = 0,
    tight_layout: bool = True,
    ax: Optional[plt.Axes] = None,
):
    """Draw grouped bar chart with elements on x-axis and model groups."""
    if elements is None:
        elements = list(df.columns)
    models = [m for m in models if m in df.index]

    n_el = len(elements)
    n_models = len(models)
    bar_width = 0.8 / max(n_models, 1)
    x = range(n_el)

    if ax is None:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    else:
        fig = ax.figure

    for i, model in enumerate(models):
        offsets = [xi + (i - (n_models - 1) / 2) * bar_width for xi in x]
        vals = df.loc[model, elements].values
        bars = ax.bar(offsets, vals, width=bar_width, label=model)

        if bar_label_fmt is not None:
            ax.bar_label(
                bars,
                labels=[bar_label_fmt % v for v in vals],
                padding=2,
                fontsize=7,
                rotation=0,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        elements,
        rotation=rotate_xticks,
        ha="right" if rotate_xticks else "center",
    )
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)

    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(frameon=True)

    if tight_layout:
        fig.tight_layout()
    return ax


def plot_two_rows_example(df: pd.DataFrame):
    """Create two stacked grouped-bar plots for trained vs API models."""
    top_models = [
        "SFT train data",
        "llama",
        "gemma",
        "olmo",
        "llama_dpo",
        "gemma_dpo",
        "olmo_dpo",
    ]
    bottom_models = [
        "SFT train data",
        "GPT-4.1",
        "GPT-O3",
        "Gemini-2.5",
        "Gemini-2.5-DSPy",
    ]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    plot_grouped_elements(
        df,
        models=top_models,
        title=None,
        ax=axes[0],
        ylabel="Frequency",
        xlabel=None,
        rotate_xticks=0,
    )
    axes[0].legend(title=None, loc="upper left")

    plot_grouped_elements(
        df,
        models=bottom_models,
        title=None,
        ax=axes[1],
        ylabel="Frequency",
        xlabel="Individual Elements",
        rotate_xticks=0,
    )
    axes[1].legend(title=None, loc="upper left")

    fig.tight_layout()
    fig.savefig("element_frequencies.png", dpi=300, bbox_inches="tight")
    return fig


def _parse_elements_from_setlike(
    x: Union[set, frozenset, Iterable, str],
) -> Optional[tuple]:
    """Convert a set-like or string representation of elements into a sorted tuple."""
    if x is None:
        return None
    if isinstance(x, (set, frozenset)):
        els = [str(e).strip() for e in x if str(e).strip()]
        return tuple(sorted(els)) if els else None
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("{") and s.endswith("}"):
            s = s[1:-1]
        els = [p.strip() for p in s.split(",") if p.strip()]
        return tuple(sorted(els)) if els else None
    try:
        els = [str(e).strip() for e in x if str(e).strip()]
        return tuple(sorted(els)) if els else None
    except TypeError:
        return None


def _parse_elements_from_formula(formula: str) -> Optional[tuple]:
    """Parse chemical elements from a composition string."""
    if not isinstance(formula, str) or not formula:
        return None
    tokens = re.findall(r"[A-Z][a-z]?", formula)
    return tuple(sorted(tokens)) if tokens else None


def top_bcc_combinations(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    bcc_elements_col: str = "BCC_elements",
    bcc_formula_col: str = "BCC",
) -> pd.DataFrame:
    """Return the most frequent BCC element combinations as a DataFrame."""
    combos = []

    for _, row in df.iterrows():
        combo = None

        if bcc_elements_col in df.columns:
            combo = _parse_elements_from_setlike(row.get(bcc_elements_col))

        if combo is None and bcc_formula_col in df.columns:
            combo = _parse_elements_from_formula(row.get(bcc_formula_col))

        if combo:
            combos.append(combo)

    total = len(df)
    counts = Counter(combos)
    most_common = counts.most_common(top_n)

    result = pd.DataFrame(
        [
            {
                "combo": "-".join(c),
                "size": len(c),
                "count": n,
                "frac": n / total if total else 0.0,
            }
            for c, n in most_common
        ]
    )
    return result.sort_values(
        ["count", "size", "combo"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


if __name__ == "__main__":
    data_dict = load_all_results()
    sft_element_frequencies = get_element_frequencies(
        data_dict["SFT train data"]
    ).sort_values(ascending=True)

    elements_by_sft_frequency = list(
        sft_element_frequencies[sft_element_frequencies > 0].index
    )

    element_frequencies_dict = {}
    bcc_combo_frequencies = {}

    for model_name, df in data_dict.items():
        print(model_name)
        frequent_bcc_combos = top_bcc_combinations(df)
        bcc_combo_frequencies[model_name] = frequent_bcc_combos
        print(frequent_bcc_combos.head(5))

        if model_name == "SFT train data":
            continue

        element_freqs = get_element_frequencies(
            df,
            element_list=elements_by_sft_frequency,
        )
        element_frequencies_dict[model_name] = element_freqs

    element_frequencies_dict["SFT train data"] = sft_element_frequencies
    element_frequency_df = pd.DataFrame.from_dict(
        element_frequencies_dict,
        orient="index",
    )
    element_frequency_df.dropna(axis=1, inplace=True)

    print("Element frequencies across models:")
    print(element_frequency_df)

    plot_two_rows_example(element_frequency_df)
