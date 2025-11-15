# Prompt tuning script for optimizing Gemini-2.5 with MIPROv2.

import os
import json
import re
import uuid

import dspy
from dspy.teleprompt import MIPROv2
import pandas as pd
from pymatgen.core.composition import Composition

import prompts


class AlloyGen(dspy.Signature):
    input_prompt = dspy.InputField(desc="prompt describing the task for the model")
    generated_composition = dspy.OutputField(
        desc=(
            "a chemical composition of a BCC structure, a B2 intermetallic that "
            "forms an alloy with the BCC phase, and the volume fraction of the B2 phase"
        )
    )


program = dspy.ChainOfThought(AlloyGen)


def load_data(filepath: str):
    with open(filepath, "r") as f:
        data = json.load(f)

    generated = []
    for _, value in data.items():
        parts = value.split("\n\n")
        generated.append(parts)

    df = pd.DataFrame({"generated_composition": generated})
    df = df.sample(frac=1).reset_index(drop=True)

    raw_data = []
    base_prompt = (
        f"{prompts.pretrained_model_prompt}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n"
        ". Try to generate compositions that are diverse in terms of elements."
    )

    for _, row in df.iterrows():
        raw_data.append(
            {
                "input_prompt": base_prompt,
                "generated_composition": row["generated_composition"],
            }
        )

    mid = len(raw_data) // 2
    train = raw_data[:mid][0:1000]
    val = raw_data[mid:][0:1000]

    trainset = [dspy.Example(**ex).with_inputs("input_prompt") for ex in train]
    valset = [dspy.Example(**ex).with_inputs("input_prompt") for ex in val]

    return trainset, valset


def diversity_metric(example, pred, trace=None):
    generated = pred.get("generated_composition", "")

    def extract(tag: str) -> str:
        m = re.search(
            rf"<\s*{tag}\s*>\s*(.*?)\s*<\s*/\s*{tag}\s*>",
            generated,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return m.group(1).strip() if m else ""

    bcc = extract("BCC")
    b2 = extract("B2")

    elements = set()
    for formula in (bcc, b2):
        if formula:
            comp = Composition(formula)
            elements.update(comp.get_el_amt_dict().keys())

    tchea = set(prompts.tchea_elements)

    print("-" * 50)
    print(generated)
    print(elements)

    return len(elements.intersection(tchea)) / len(tchea) if tchea else 0.0


def parse_output(output: str):
    lines = output.split("\n")
    bcc = lines[0].strip().replace("<BCC>", "").replace("</BCC>", "").strip()
    b2 = lines[1].strip().replace("<B2>", "").replace("</B2>", "").strip()
    vol = float(
        lines[2].strip().replace("<B2 Volume>", "").replace("</B2 Volume>", "").strip()
    )
    return bcc, b2, vol


def sample_once(optimized, base_prompt: str) -> str:
    nonce = str(uuid.uuid4())[:8]
    pred = optimized(input_prompt=f"{base_prompt}\n# nonce: {nonce}")
    return (pred.generated_composition or "").strip()


def main(
    data_path: str,
    optimization_control: str = "medium",
    num_generations: int = 1000,
):
    lm = dspy.LM(
        "gemini/gemini-2.5-pro-preview-03-25",
        api_key=os.getenv("GOOGLE_KEY"),
        temperature=1.0,
        max_tokens=10000,
        top_p=1.0,
        top_k=40,
    )
    dspy.configure(lm=lm)

    trainset, valset = load_data(data_path)

    teleprompter = MIPROv2(
        metric=diversity_metric,
        auto=optimization_control,
        verbose=True,
    )

    optimized = teleprompter.compile(
        student=program,
        trainset=trainset,
        valset=valset,
        minibatch=True,
        minibatch_size=10,
        minibatch_full_eval_steps=5,
        provide_traceback=True,
    )

    optimized.save(f"alloy_gen_bccb2_miprov2_{optimization_control}.json")

    bcc_list = []
    b2_list = []
    b2_vol_list = []

    ip_prompt = (
        f"{prompts.pretrained_model_prompt}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n"
        ". Try to generate compositions that are diverse in terms of elements."
    )

    remaining = num_generations
    while remaining > 0:
        gen = sample_once(optimized, ip_prompt)
        if gen == "":
            print("Generated composition is empty, skipping...")
            continue

        with open(f"bcc_b2_gen_dspy_{optimization_control}.txt", "a") as f:
            f.write(f"{gen}\n\n")

        try:
            bcc, b2, vol = parse_output(gen)
            bcc_list.append(bcc)
            b2_list.append(b2)
            b2_vol_list.append(vol)
            remaining -= 1
        except Exception as e:
            print(f"Error parsing output: {gen}")
            print(f"Exception: {e}")
            continue

    df = pd.DataFrame(
        {
            "BCC": bcc_list,
            "B2": b2_list,
            "B2 Volume %": b2_vol_list,
        }
    )
    df.to_csv(f"bcc_b2_gen_dspy_{optimization_control}.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to combined_pairs.json (processed SFT data).",
    )
    parser.add_argument(
        "--optimization-control",
        type=str,
        default="medium",
        choices=["light", "medium", "heavy"],
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=1000,
    )
    args = parser.parse_args()

    main(
        data_path=args.data_path,
        optimization_control=args.optimization_control,
        num_generations=args.num_generations,
    )
