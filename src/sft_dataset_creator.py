import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import prompts


def sample_fractions_from_normal(
    mean: float = 45,
    std_dev: float = 15,
    num_samples: int = 10,
    decimal_places: int = 2,
) -> list[float]:
    """Sample B2 volume fractions from a clipped normal distribution."""
    samples = np.random.normal(mean, std_dev, num_samples)
    fractions = [
        round(round(sample / 0.05) * 0.05, decimal_places)
        for sample in samples
        if 20 <= sample <= 70
    ]
    return fractions


def sample_uniform_percentage(
    min_percent: float = 20,
    max_percent: float = 70,
    samples: int = 1,
) -> list[float]:
    """Sample percentages uniformly between given bounds and return as decimals."""
    min_decimal = min_percent / 100
    max_decimal = max_percent / 100
    return [random.uniform(min_decimal, max_decimal) for _ in range(samples)]


def permute_combined_pairs(bcc_composition: list[str], b2_compositions: list[str]):
    """Generate all BCC–B2 composition pairs."""
    combined_pairs = []
    for bcc_comp in bcc_composition:
        for b2_comp in b2_compositions:
            combined_pairs.append((bcc_comp, b2_comp))
    return combined_pairs


def pair_generation_ip(combined_pairs: list[tuple[str, str]], number_of_combinations: int):
    """Format paired BCC/B2 compositions with sampled B2 volume fractions."""
    formatted_input_strings = []
    for pair in combined_pairs:
        if number_of_combinations > 10:
            b2_volumes = sample_fractions_from_normal(
                num_samples=int(number_of_combinations + 0.1 * number_of_combinations)
            )
        else:
            b2_volumes = sample_fractions_from_normal()

        for b2_volume in b2_volumes[:number_of_combinations]:
            prompt = prompts.prompt_bcc_b2
            condition1 = prompts.condition1
            condition2 = prompts.condition2

            formatted_string = (
                f"{prompt}\n"
                f"{condition1}\n"
                f"{condition2}\n\n"
                f"<BCC>{pair[0]}</BCC>\n"
                f"<B2>{pair[1]}</B2>\n"
                f"<B2 Volume>{b2_volume}</B2 Volume>"
            )
            formatted_input_strings.append(formatted_string)

    return formatted_input_strings


def bcc_generation_ip(bcc: list[str]):
    """Format BCC-only compositions."""
    formatted_input_strings = []
    for bcc_comp in bcc:
        prompt = prompts.prompt_bcc
        condition1 = prompts.condition1
        condition2 = prompts.condition2
        formatted_string = (
            f"{prompt}\n{condition1}\n{condition2}\n\n<BCC>{bcc_comp}</BCC>"
        )
        formatted_input_strings.append(formatted_string)
    return formatted_input_strings


def b2_generation_ip(b2: list[str]):
    """Format B2-only compositions."""
    formatted_input_strings = []
    for b2_comp in b2:
        prompt = prompts.prompt_b2
        condition1 = prompts.condition1
        condition2 = prompts.condition2
        formatted_string = (
            f"{prompt}\n{condition1}\n{condition2}\n\n<B2>{b2_comp}</B2>"
        )
        formatted_input_strings.append(formatted_string)
    return formatted_input_strings


def main(bcc_path: str, b2_path: str):
    """Load BCC/B2 datasets and return formatted training strings."""
    bcc_data = pd.read_csv(bcc_path)
    b2_data = pd.read_csv(b2_path)

    reduced_bcc = bcc_data["reduced_compositions"].tolist()
    reduced_b2 = b2_data["reduced_compositions"].tolist()

    combined_pairs = permute_combined_pairs(reduced_bcc, reduced_b2)
    pair_generation_training = pair_generation_ip(combined_pairs, 3)
    bcc_generation_training = bcc_generation_ip(reduced_bcc)
    b2_generation_training = b2_generation_ip(reduced_b2)

    return pair_generation_training, bcc_generation_training, b2_generation_training


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate formatted input strings for the model."
    )
    parser.add_argument(
        "--bcc_path",
        type=str,
        help="Path to the BCC dataset",
        required=True,
    )
    parser.add_argument(
        "--b2_path",
        type=str,
        help="Path to the B2 dataset",
        required=True,
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for JSON files",
        required=True,
    )
    parser.add_argument(
        "--pair_fname",
        type=str,
        help="Filename for paired data (.json)",
        default="combined_pairs.json",
    )
    parser.add_argument(
        "--bcc_fname",
        type=str,
        help="Filename for BCC-only data (.json)",
        default="bcc.json",
    )
    parser.add_argument(
        "--b2_fname",
        type=str,
        help="Filename for B2-only data (.json)",
        default="b2.json",
    )

    args = parser.parse_args()

    pair_training, bcc_training, b2_training = main(args.bcc_path, args.b2_path)

    training_sets = [
        (pair_training, args.pair_fname),
        (bcc_training, args.bcc_fname),
        (b2_training, args.b2_fname),
    ]

    os.makedirs(args.output, exist_ok=True)

    for training_set, filename in training_sets:
        op_file = {index: string for index, string in enumerate(training_set)}
        op_path = os.path.join(args.output, filename)
        with open(op_path, "w") as f:
            json.dump(op_file, f, indent=4)

    print("Formatted input strings generated successfully!")
