import os
import numpy as np
import pandas as pd


def aggregate_all_temps(tc_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-temperature rows into one summary row per temperature."""
    temp_groups = tc_df.groupby("Temperature")
    temp_rows = []
    for temp, group in temp_groups:
        temp_rows.append(aggregate_temp(temp, group))
    return pd.DataFrame(temp_rows)


def aggregate_temp(temp: float, temp_df: pd.DataFrame) -> dict:
    """Aggregate all phase information for a single temperature."""
    result = {"temperature": temp}

    temp_df["Phase"] = temp_df["Phase"].fillna("")

    bccs = temp_df[
        temp_df["Phase"].str.startswith("BCC_B2") & (temp_df["IsOrdered"] == 0)
    ]
    result["num_bccs"] = bccs.shape[0]
    result["%_bcc"] = bccs["Quantity"].sum()

    b2s = temp_df[
        temp_df["Phase"].str.startswith("BCC_B2") & (temp_df["IsOrdered"] == 1)
    ]
    result["num_b2s"] = b2s.shape[0]
    result["%_b2"] = b2s["Quantity"].sum()

    liquids = temp_df[temp_df["Phase"].str.startswith("LIQUID")]
    result["num_liquids"] = liquids.shape[0]
    result["%liquid"] = liquids["Quantity"].sum()

    others = temp_df[
        ~temp_df["Phase"].str.startswith("BCC_B2")
        & ~temp_df["Phase"].str.startswith("LIQUID")
    ]
    result["num_other"] = others.shape[0]
    result["%_other"] = others["Quantity"].sum()

    # Composition-weighted lattice parameters
    if bccs.shape[0] > 0:
        bcc_lp = (
            (bccs["Quantity"] / bccs["Quantity"].sum()) * bccs["LatticeParameter"]
        ).sum()
    else:
        bcc_lp = np.nan

    if b2s.shape[0] > 0:
        b2_lp = (
            (b2s["Quantity"] / b2s["Quantity"].sum()) * b2s["LatticeParameter"]
        ).sum()
    else:
        b2_lp = np.nan

    result["bcc_lattice"] = bcc_lp
    result["b2_lattice"] = b2_lp
    result["b2_bcc_lattice_mismatch"] = (2 * np.abs(bcc_lp - b2_lp)) / (bcc_lp + b2_lp)

    return result


def bcc_forms_first(temp_df: pd.DataFrame) -> bool:
    """Check if BCC forms at a higher or equal temperature than B2."""
    max_bcc_temp = temp_df[temp_df["num_bccs"] > 0]["temperature"].max()
    max_b2_temp = temp_df[temp_df["num_b2s"] > 0]["temperature"].max()
    return max_bcc_temp >= max_b2_temp


def bcc_b2_anywhere(temp_df: pd.DataFrame) -> bool:
    """Check if BCC and B2 coexist at any temperature."""
    bcc_b2_rows = temp_df[
        (temp_df["num_bccs"] > 0) & (temp_df["num_b2s"] > 0)
    ]
    return bcc_b2_rows.shape[0] > 0


def b2_at_room_temp(temp_df: pd.DataFrame) -> bool:
    """Check if B2 exists at or below a chosen room-temperature threshold."""
    room_temp_row = temp_df[temp_df["temperature"] <= 375].iloc[0]
    return bool(room_temp_row["num_b2s"] > 0)


def others_ever_exceed_threshold(
    temp_df: pd.DataFrame, threshold: float = 0.1
) -> bool:
    """Check if non-BCC/B2 phases ever exceed a quantity threshold."""
    others_exceed_rows = temp_df[temp_df["%_other"] > threshold]
    return others_exceed_rows.shape[0] > 0


def score_tc_df(tc_df: pd.DataFrame) -> dict:
    """Compute a thermodynamic score based on heuristic phase rules."""
    temp_df = aggregate_all_temps(tc_df)

    score = {}
    score["bcc_b2_anywhere"] = bcc_b2_anywhere(temp_df)
    score["bcc_forms_first"] = bcc_forms_first(temp_df)
    score["b2_at_room_temp"] = b2_at_room_temp(temp_df)
    score["others_ever_exceed_10%"] = others_ever_exceed_threshold(
        temp_df, threshold=0.1
    )
    score["min_lattice_mismatch"] = temp_df["b2_bcc_lattice_mismatch"].min()

    # Guard against NaN in lattice mismatch when aggregating the final score.
    if pd.isnull(score["min_lattice_mismatch"]):
        score["min_lattice_mismatch"] = 1

    score["overall_score"] = (
        -1000 * (not score["bcc_b2_anywhere"])
        + -100 * (not score["bcc_forms_first"])
        + -10 * (not score["b2_at_room_temp"])
        + -(score["others_ever_exceed_10%"])
        + -score["min_lattice_mismatch"]
    )

    return score


def main(ip_path: str, op_path: str) -> None:
    """Iterate over Thermo-Calc CSVs in a directory and write a scored summary."""
    dfs = os.listdir(ip_path)

    bcc = []
    b2 = []
    b2_volumes = []
    output_scores = []
    raw_outputs = []

    for i, df_name in enumerate(dfs):
        if not df_name.startswith("raw_"):
            continue

        try:
            data = pd.read_csv(os.path.join(ip_path, df_name))

            gen_bcc = data["BCC_Input"].unique()[0]
            gen_b2 = data["B2_Input"].unique()[0]
            b2_volume = data["B2_Volume_Input"].unique()[0]

            raw_op = (
                f"<BCC>{gen_bcc}</BCC>\n"
                f"<B2>{gen_b2}</B2>\n"
                f"<B2_Volume>{b2_volume}</B2_Volume>"
            )

            try:
                output_score = score_tc_df(data)["overall_score"]
            except Exception as e:
                output_score = -1110
                print(f"Error scoring {df_name}: {e}")

            bcc.append(gen_bcc)
            b2.append(gen_b2)
            b2_volumes.append(b2_volume)
            output_scores.append(output_score)
            raw_outputs.append(raw_op)

        except Exception as e:
            print(f"Error processing {df_name}: {e}")
            continue

    print(f"Length of bcc: {len(bcc)}")
    print(f"Length of b2: {len(b2)}")
    print(f"Length of b2_volumes: {len(b2_volumes)}")
    print(f"Length of output_scores: {len(output_scores)}")
    print(f"Length of raw_outputs: {len(raw_outputs)}")

    op_df = pd.DataFrame(
        {
            "bcc": bcc,
            "b2": b2,
            "b2_volume": b2_volumes,
            "reward": output_scores,
            "raw_output": raw_outputs,
        }
    )

    op_df.to_csv(op_path, index=False)


if __name__ == "__main__":
    ip_op_paths = {
        "agentic_gemini": (
            "data/thermocalc_op/agentic_gemini",
            "data/reward_function_op/eval_ai4mat/agentic_gemini.csv",
        ),
        "agentic_gpt4": (
            "data/thermocalc_op/agentic_gpt4",
            "data/reward_function_op/eval_ai4mat/agentic_gpt4.csv",
        ),
    }

    for key, (ip_path, op_path) in ip_op_paths.items():
        print(f"Processing {key}...")
        main(ip_path, op_path)
        print(f"Processing complete for {key}.")
