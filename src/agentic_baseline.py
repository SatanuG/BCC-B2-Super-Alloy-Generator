import os
import csv
import argparse
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from IPython.display import Image
from io import BytesIO
from PIL import Image as PILImage

import opaque_model_generation


os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_KEY", "")
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_KEY", "")


class SuperAlloyState(TypedDict):
    generated_triplet: str
    feedback: str
    is_valid: str


class Feedback(BaseModel):
    grade: Literal["Valid", "Invalid"] = Field(description="Overall assessment of the proposed triplet.")
    feedback: str = Field(description="Short explanation of the decision.")


def llm_call_generator(state: SuperAlloyState):
    """Generate a new BCC/B2/B2-volume triplet, optionally conditioned on prior feedback."""
    prompt = opaque_model_generation.few_shot_input()

    if state.get("feedback"):
        msg = llm.invoke(f"{prompt}. Use this feedback: {state['feedback']}")
    else:
        msg = llm.invoke(prompt)

    return {"generated_triplet": msg.content}


def llm_call_evaluator(state: SuperAlloyState):
    """Evaluate the generated triplet and return structured feedback."""
    evaluation = evaluator.invoke(
        f"Evaluate the following triplet and return a grade with an explanation:\n{state['generated_triplet']}"
    )
    return {"is_valid": evaluation.grade, "feedback": evaluation.feedback}


def route_alloy(state: SuperAlloyState):
    """Decide whether to stop or request a revised generation."""
    if state["is_valid"] == "Valid":
        return "Accepted"
    return "Rejected + Feedback"


def build_workflow():
    """Construct the generator–evaluator loop."""
    g = StateGraph(SuperAlloyState)
    g.add_node("llm_call_generator", llm_call_generator)
    g.add_node("llm_call_evaluator", llm_call_evaluator)

    g.add_edge(START, "llm_call_generator")
    g.add_edge("llm_call_generator", "llm_call_evaluator")
    g.add_conditional_edges(
        "llm_call_evaluator",
        route_alloy,
        {"Accepted": END, "Rejected + Feedback": "llm_call_generator"},
    )
    return g.compile()


def save_workflow_graph(workflow, filename):
    """Render the LangGraph workflow as a PNG."""
    img = Image(workflow.get_graph().draw_mermaid_png())
    png_bytes = img.data
    pil_image = PILImage.open(BytesIO(png_bytes))
    pil_image.save(filename, "png")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-gen", type=int, default=1000)
    p.add_argument("--use-openai", action="store_true")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--workflow-image", type=str, default="agentic_workflow.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Model selection
    if args.use_openai:
        llm = init_chat_model("openai:gpt-4.1", temperature=1.0)
        op_file = "openai_baseline.csv"
    else:
        llm = init_chat_model("google_genai:gemini-2.5-flash", temperature=1.0)
        op_file = "gemini_baseline.csv"

    evaluator = llm.with_structured_output(Feedback)
    workflow = build_workflow()
    save_workflow_graph(workflow, args.workflow_image)

    output_csv = os.path.join(args.output_dir, op_file)
    header = ["BCC", "B2", "B2 Volume", "feedback", "raw_output"]

    # Create CSV header if needed
    write_header = not os.path.isfile(output_csv) or os.path.getsize(output_csv) == 0
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)

    # Main generation loop
    i = 0
    while i < args.num_gen:
        try:
            state = workflow.invoke(input={}, max_iterations=5)
            bcc, b2, b2_vol = opaque_model_generation.parse_output(state["generated_triplet"])

            row = [bcc, b2, b2_vol, state["feedback"], state["generated_triplet"]]
            with open(output_csv, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)

            i += 1
            print(f"{i}/{args.num_gen} completed")
        except Exception as e:
            print("Error:", e)
            continue
