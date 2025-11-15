import ast
import json

import pandas as pd
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.conversions import StrToComposition
from pymatgen.core import Composition
from pymatgen.io.cif import CifParser

from conversion_utilities import compute_master_composition, molar_to_stoichiometric
from fetch_alloys_mp20 import is_alloy


def load_api_baselines(feature: bool = True) -> dict:
    base_path = "data/baselines/"
    filenames = {
        "GPT-4.1": "output_gpt_4-1_fewshot.csv",
        "GPT-O3": "output_gpt_o3_fewshot.csv",
        "Gemini-2.5": "output_gemini_fewshot.csv",
        "Gemini-2.5-DSPY": "prompt_optimized_gemini.csv",
        "Agentic-GPT": "agentic_baseline_openai_gpt4_1.csv",
        "Agentic-Gemini": "agentic_baseline_gemini_2.5_flash.csv",
    }

    model_feature_dict = {}
    for model_name, filename in filenames.items():
        print(model_name)
        print("-" * 40)
        df = pd.read_csv(base_path + filename)

        formulae = []
        for _, row in df.iterrows():
            try:
                bcc = row["BCC"]
                b2 = row["B2"]
                b2_volume = float(row["B2 Volume"])
                try:
                    master_composition = compute_master_composition(bcc, b2, b2_volume)
                except Exception as e:
                    print(f"Error in composition computation {e}")
                    continue
                try:
                    stoic_composition = molar_to_stoichiometric(master_composition)
                except Exception:
                    print("Error in stoichiometric conversion")
                    continue

                formulae.append(stoic_composition)
            except Exception:
                print("incorrect column name")
                continue

        print(f"Number of alloys: {len(formulae)}")

        df_gt = pd.DataFrame({"formula": formulae})

        if len(df_gt) > 1000:
            df_gt = df_gt.sample(n=1000, random_state=42).reset_index(drop=True)
            print(f"Sampled down to {len(df_gt)} entries")

        if feature:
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
            bg_data_featurized.dropna(inplace=True)
            print(f"Dataframe for {model_name} is of {len(bg_data_featurized)}")

            model_feature_dict[model_name] = bg_data_featurized
        else:
            model_feature_dict[model_name] = df_gt

    return model_feature_dict


def load_cif_baselines(feature: bool = True) -> dict:
    base_path = "data/baselines/"
    filenames = {
        "CDVAE": "cdvae.csv",
        "Crystal-LLM-7B": "llama-2-7B_1.0_1.0.csv",
        "Crystal-LLM-13B": "llama-2-13B_0.7_1.0.csv",
        "Crystal-LLM-70B": "llama-2-70B_1.0_1.0.csv",
    }

    model_feature_dict = {}
    for model_name, filename in filenames.items():
        print(model_name)
        print("-" * 40)
        df = pd.read_csv(base_path + filename)

        formulae = []
        for _, row in df.iterrows():
            try:
                parser = CifParser.from_str(row["cif"])
                formula = Composition(parser.parse_structures()[0].formula)
                if is_alloy(formula):
                    formulae.append(formula)
            except Exception as e:
                print(e)
                continue

        print(f"Number of alloys: {len(formulae)}")
        df_gt = pd.DataFrame({"formula": formulae})

        if feature:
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
            bg_data_featurized.dropna(inplace=True)
            print(f"Dataframe for {model_name} is of {len(bg_data_featurized)}")

            model_feature_dict[model_name] = bg_data_featurized
        else:
            model_feature_dict[model_name] = df_gt

    return model_feature_dict


def load_random_search(feature: bool = True) -> pd.DataFrame:
    path = "data/baselines/neal_random_sample_rewards.json"
    data = []
    with open(path, "r") as f:
        for line in f:
            entry = json.loads(line)
            for key in [
                "Global Composition",
                "BCC_Input",
                "B2_Input",
                "master_composition",
            ]:
                if isinstance(entry.get(key), str):
                    entry[key] = ast.literal_eval(entry[key])
            data.append(entry)

    df = pd.DataFrame(data)
    formulae = [
        molar_to_stoichiometric(master_composition)
        for master_composition in df["master_composition"].tolist()
    ]

    df_gt = pd.DataFrame({"formula": formulae})

    if feature:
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
        bg_data_featurized.dropna(inplace=True)

        return bg_data_featurized

    return df_gt


if __name__ == "__main__":
    load_api_baselines()
