import json
import random

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from smact import element_dictionary, metals
from smact.screening import pauling_test

from conversion_utilities import compute_master_composition
from load_data import load_all_csv
from preprocess_baseline_cifs import (
    load_api_baselines,
    load_cif_baselines,
    load_random_search,
)

random.seed(1234)


def check_compositional_validity(comp: str) -> bool:
    """Return True if the string can be parsed as a pymatgen Composition."""
    try:
        Composition(comp)
        return True
    except Exception:
        return False


def check_smact_validity(comp: str) -> bool:
    """Return True if the composition passes the SMACT Pauling test."""
    try:
        return smact_pauling_only(comp)
    except Exception:
        return False


def smact_pauling_only(comp_str: str) -> bool:
    """
    Return True if the composition passes the Pauling electronegativity test
    for at least one combination of oxidation states.
    """
    try:
        parsed = Composition(comp_str)
        elem_symbols = tuple(el.symbol for el in parsed.elements)
    except Exception as e:
        print(f"Error parsing composition: {e}")
        return False

    if all(sym in metals for sym in elem_symbols):
        return True

    try:
        space = element_dictionary(elem_symbols)
    except NameError as e:
        print(f"[SMACT Error] {e}")
        return False

    smact_elems = [e[1] for e in space.items()]
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = [e.oxidation_states for e in smact_elems]

    if any(len(ox) == 0 for ox in ox_combos):
        return False

    for ox_states in itertools.product(*ox_combos):
        try:
            if pauling_test(ox_states, electronegs):
                return True
        except TypeError:
            continue

    return False


def get_compositional_validity(path: str) -> dict:
    """Compute SMACT-based compositional validity for all models and baselines."""
    model_names = ["gemma", "llama", "olmo", "gemma_dpo", "llama_dpo", "olmo_dpo"]
    sft_compositional_validity = {}

    for model in model_names:
        all_csvs = load_all_csv(f"{path}{model}/")
        csv = all_csvs[model]
        good_comp = 0
        bad_comp_examples = []

        for _, row in csv.iterrows():
            try:
                alloy_comp = compute_master_composition(
                    row["bcc"],
                    row["b2"],
                    row["b2_volume"],
                )
                if smact_pauling_only(alloy_comp):
                    good_comp += 1
                else:
                    bad_comp_examples.append(str(alloy_comp))
            except Exception:
                bad_comp_examples.append(str(alloy_comp))
                continue

        sft_compositional_validity[model] = {
            "validity": round(float(good_comp / len(csv)), 4),
            "support": len(csv),
            "error compositions": bad_comp_examples,
        }

    baseline_dfs = load_cif_baselines(feature=False)
    for name, df in baseline_dfs.items():
        good_comp = 0
        bad_comp_examples = []
        for _, row in df.iterrows():
            f = str(row["formula"]).replace(" ", "")
            if smact_pauling_only(f):
                good_comp += 1
            else:
                bad_comp_examples.append(f)

        sft_compositional_validity[name] = {
            "validity": round(float(good_comp / len(df)), 4),
            "support": len(df),
            "error compositions": bad_comp_examples,
        }

    good_comp = 0
    bad_comp_examples = []
    random_df = load_random_search(feature=False)
    for _, row in random_df.iterrows():
        f = str(row["formula"])
        if smact_pauling_only(f):
            good_comp += 1
        else:
            bad_comp_examples.append(f)

    sft_compositional_validity["random"] = {
        "validity": round(float(good_comp / len(random_df)), 4),
        "support": len(random_df),
        "error compositions": bad_comp_examples,
    }

    baseline_dfs = load_api_baselines(feature=False)
    for name, df in baseline_dfs.items():
        good_comp = 0
        bad_comp_examples = []
        for _, row in df.iterrows():
            f = str(row["formula"]).replace(" ", "")
            if smact_pauling_only(f):
                good_comp += 1
            else:
                bad_comp_examples.append(f)

        sft_compositional_validity[name] = {
            "validity": round(float(good_comp / len(df)), 4),
            "support": len(df),
            "error compositions": bad_comp_examples,
        }

    return sft_compositional_validity


if __name__ == "__main__":
    base_path = "data/reward_function_op/"
    comp_validity = get_compositional_validity(base_path)

    output_file = "composition_validity.json"
    with open(output_file, "w") as f:
        json.dump(comp_validity, f, indent=4)

    print(f"Composition validity metrics saved to {output_file}")
