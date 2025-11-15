import argparse
import random

import datasets
import pandas as pd

import prompts  # local module containing prompt templates


def dpo_dataset_creator(data: pd.DataFrame, output_dir: str) -> None:
    """
    Given a DataFrame with columns ['reward', 'raw_output'], create
    pairwise preference data for DPO training and save as a Hugging Face
    dataset to `output_dir/dpo_training_data.hf`.
    """
    # Sort by reward (descending: best first)
    data = data.sort_values(by="reward", ascending=False).reset_index(drop=True)

    # Build the generation instruction from prompt templates
    generation_instruction = (
        f"{prompts.prompt_bcc_b2}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n\n"
    )

    comparison_pairs = []

    # Take the top 1250 rows and, for each, sample 100 "worse" examples
    for idx, row1 in data.iterrows():
        if idx > 1249:
            break

        print(f"Processing {idx}/{len(data)}")

        i = 0
        visited_ids = set()
        while i < 100:
            randomly_selected_id = random.randint(idx + 1, len(data) - 1)
            if randomly_selected_id in visited_ids:
                continue

            visited_ids.add(randomly_selected_id)
            row2 = data.iloc[randomly_selected_id]
            i += 1

            temp_dict = {
                "prompt": generation_instruction,
                "chosen": row1["raw_output"],
                "rejected": row2["raw_output"],
                "score_chosen": float(row1["reward"]),
                "score_rejected": float(row2["reward"]),
            }

            comparison_pairs.append(temp_dict)

    print(f"Total number of pairs for DPO training: {len(comparison_pairs)}")
    dpo_dataset = datasets.Dataset.from_list(comparison_pairs)
    dpo_dataset.save_to_disk(f"{output_dir}/dpo_training_data.hf")


def run(data_path: str, output_dir: str) -> None:
    data = pd.read_csv(data_path)
    dpo_dataset_creator(data=data, output_dir=output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a DPO pairwise preference dataset from scored generations."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to CSV file containing at least 'reward' and 'raw_output' columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where the DPO dataset will be saved.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(data_path=args.data_path, output_dir=args.output_dir)
