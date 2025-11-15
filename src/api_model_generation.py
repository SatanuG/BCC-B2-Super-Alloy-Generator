import os
import json

import openai
from google import genai
import pandas as pd
from tqdm import tqdm

import prompts


def get_gpt_response(prompt, model):
    """Return text output from an OpenAI model."""
    client = openai.OpenAI(api_key=os.getenv("OPENAI_KEY"))
    response = client.responses.create(
        model=model,
        input=prompt,
        temperature=1.0,
        top_p=1.0,
    )

    if model == "o3-2025-04-16":
        return response.output[1].content[0].text
    elif model == "gpt-4.1":
        return response.output[0].content[0].text


def get_gemini_response(prompt, model="gemini-2.5-flash-preview-04-17"):
    """Return text output from a Gemini model."""
    client = genai.Client(api_key=os.getenv("GOOGLE_KEY"))
    response = client.models.generate_content(
        model=model,
        contents=[prompt],
        config=genai.types.GenerateContentConfig(
            temperature=1.0,
            top_p=1.0,
        ),
    )
    return response.text


def one_shot_input():
    """Construct a one-shot prompt using one example."""
    data = pd.read_csv("data/reward_function_op/rewards_func_op.csv")
    data = data.sample(n=1, random_state=42)
    example_string = "".join("\n" + str(i) + "\n" for i in data["raw_output"])

    return (
        f"{prompts.pretrained_model_prompt}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n\n"
        f"Example generation:\n{example_string}"
    )


def zero_shot_input():
    """Construct a zero-shot prompt specifying the output format."""
    return (
        f"{prompts.pretrained_model_prompt}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n"
        "Use the following format:\n"
        "<BCC>[formula]</BCC>\n"
        "<B2>[formula]</B2>\n"
        "<B2_Volume>[float]</B2_Volume>\n\n"
    )


def few_shot_input():
    """Construct a few-shot prompt using top and bottom examples."""
    data = pd.read_csv("data/reward_function_op/rewards_func_op.csv")
    data = data.sort_values(by="reward", ascending=False)

    good = data.iloc[:10]
    bad = data.iloc[-10:]

    good_txt = "".join("\n" + str(i) + "\n" for i in good["raw_output"])
    bad_txt = "".join("\n" + str(i) + "\n" for i in bad["raw_output"])

    return (
        f"{prompts.pretrained_model_prompt}\n"
        f"{prompts.condition1}\n"
        f"{prompts.condition2}\n\n"
        f"Examples of good generations:\n{good_txt}\n\n"
        f"Examples of bad generations:\n{bad_txt}\n\n"
    )


def known_prompting_input():
    """Append additional prompting instructions."""
    oneshot = one_shot_input()
    fewshot = few_shot_input()
    return (
        f"{oneshot}\n{prompts.known_prompting}\n\n",
        f"{fewshot}\n{prompts.known_prompting}\n\n",
    )


def parse_output(output):
    """Extract BCC, B2, and B2 volume fields from model output."""
    lines = output.split("\n")
    bcc = lines[0].strip().replace("<BCC>", "").replace("</BCC>", "").strip()
    b2 = lines[1].strip().replace("<B2>", "").replace("</B2>", "").strip()
    b2_volume = float(
        lines[2]
        .strip()
        .replace("<B2_Volume>", "")
        .replace("</B2_Volume>", "")
        .strip()
    )
    return bcc, b2, b2_volume


def run_zero_shot(samples: int, op_dir: str, gemini_only: bool = False):
    """Run zero-shot prompting."""
    if not os.path.exists(op_dir):
        os.makedirs(op_dir)

    if gemini_only:
        pbar = tqdm(total=samples, desc="Gemini zero shot")
        for i in range(samples):
            prompt = zero_shot_input()
            output = get_gemini_response(prompt)
            with open(os.path.join(op_dir, "output_gemini_zero_shot.json"), "a") as f:
                f.write(json.dumps({i: output}) + "\n")
            pbar.update(1)
        pbar.close()
        return

    pbar = tqdm(total=samples, desc="O3 zero shot")
    for i in range(samples):
        prompt = zero_shot_input()
        output = get_gpt_response(prompt, "o3-2025-04-16")
        with open(os.path.join(op_dir, "output_gpt_o3_zero_shot.json"), "a") as f:
            f.write(json.dumps({i: output}) + "\n")
        pbar.update(1)
    pbar.close()

    pbar = tqdm(total=samples, desc="GPT-4.1 zero shot")
    for i in range(samples):
        prompt = zero_shot_input()
        output = get_gpt_response(prompt, "gpt-4.1")
        with open(os.path.join(op_dir, "output_gpt_4-1_zero_shot.json"), "a") as f:
            f.write(json.dumps({i: output}) + "\n")
        pbar.update(1)
    pbar.close()

    pbar = tqdm(total=samples, desc="Gemini zero shot")
    for i in range(samples):
        prompt = zero_shot_input()
        output = get_gemini_response(prompt)
        with open(os.path.join(op_dir, "output_gemini_zero_shot.json"), "a") as f:
            f.write(json.dumps({i: output}) + "\n")
        pbar.update(1)
    pbar.close()


def run_oneshot(samples: int, op_dir: str, gemini_only: bool = False):
    """Run one-shot prompting."""
    if not os.path.exists(op_dir):
        os.makedirs(op_dir)

    def write_csv(path, bcc, b2, vol):
        pd.DataFrame({"BCC": bcc, "B2": b2, "B2 Volume": vol}).to_csv(path, index=False)

    if gemini_only:
        bcc, b2, vol = [], [], []
        pbar = tqdm(total=samples, desc="Gemini one shot")
        for _ in range(samples):
            output = get_gemini_response(one_shot_input())
            try:
                x, y, z = parse_output(output)
                bcc.append(x)
                b2.append(y)
                vol.append(z)
                pbar.update(1)
            except Exception:
                pass
        pbar.close()
        write_csv(os.path.join(op_dir, "output_gemini_oneshot.csv"), bcc, b2, vol)
        return

    # O3
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="O3 one shot")
    for _ in range(samples):
        output = get_gpt_response(one_shot_input(), "o3-2025-04-16")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_o3_oneshot.csv"), bcc, b2, vol)

    # GPT-4.1
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="GPT-4.1 one shot")
    for _ in range(samples):
        output = get_gpt_response(one_shot_input(), "gpt-4.1")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_4-1_oneshot.csv"), bcc, b2, vol)

    # Gemini
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="Gemini one shot")
    for _ in range(samples):
        output = get_gemini_response(one_shot_input())
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gemini_oneshot.csv"), bcc, b2, vol)


def run_fewshot(samples: int, op_dir: str, gemini_only: bool = False):
    """Run few-shot prompting."""
    if not os.path.exists(op_dir):
        os.makedirs(op_dir)

    def write_csv(path, bcc, b2, vol):
        pd.DataFrame({"BCC": bcc, "B2": b2, "B2 Volume": vol}).to_csv(path, index=False)

    if gemini_only:
        bcc, b2, vol = [], [], []
        pbar = tqdm(total=samples, desc="Gemini few shot")
        for _ in range(samples):
            output = get_gemini_response(few_shot_input())
            try:
                x, y, z = parse_output(output)
                bcc.append(x)
                b2.append(y)
                vol.append(z)
                pbar.update(1)
            except Exception:
                pass
        pbar.close()
        write_csv(os.path.join(op_dir, "output_gemini_fewshot.csv"), bcc, b2, vol)
        return

    # O3
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="O3 few shot")
    for _ in range(samples):
        output = get_gpt_response(few_shot_input(), "o3-2025-04-16")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_o3_fewshot.csv"), bcc, b2, vol)

    # GPT-4.1
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="GPT-4.1 few shot")
    for _ in range(samples):
        output = get_gpt_response(few_shot_input(), "gpt-4.1")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_4-1_fewshot.csv"), bcc, b2, vol)

    # Gemini
    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="Gemini few shot")
    for _ in range(samples):
        output = get_gemini_response(few_shot_input())
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gemini_fewshot.csv"), bcc, b2, vol)


def run_known_alloys(samples: int, op_dir: str, gemini_only: bool = False):
    """Run prompting with prompts containing known alloy information."""
    prompt_oneshot, prompt_fewshot = known_prompting_input()

    if not os.path.exists(op_dir):
        os.makedirs(op_dir)

    def write_csv(path, bcc, b2, vol):
        pd.DataFrame({"BCC": bcc, "B2": b2, "B2 Volume": vol}).to_csv(path, index=False)

    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="GPT-4.1 one shot")
    for _ in range(samples):
        output = get_gpt_response(prompt_oneshot, "gpt-4.1")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_4-1_one_shot.csv"), bcc, b2, vol)

    bcc, b2, vol = [], [], []
    pbar = tqdm(total=samples, desc="GPT-4.1 few shot")
    for _ in range(samples):
        output = get_gpt_response(prompt_fewshot, "gpt-4.1")
        try:
            x, y, z = parse_output(output)
            bcc.append(x)
            b2.append(y)
            vol.append(z)
            pbar.update(1)
        except Exception:
            pass
    pbar.close()
    write_csv(os.path.join(op_dir, "output_gpt_4-1_few_shot.csv"), bcc, b2, vol)


if __name__ == "__main__":
    with open("few_shot_instruction.txt", "w") as f:
        f.write(few_shot_input())
