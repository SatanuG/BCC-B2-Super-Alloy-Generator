from trl import DPOConfig, DPOTrainer
from peft import PeftModel
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    BitsAndBytesConfig,
)
import datasets
import os
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    filename=f"log/rl_{time.strftime('%Y-%m-%d_%H-%M-%S')}.log",
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="w",
)

IGNORE_INDEX = -100
MAX_LENGTH = 512
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict,
    llama_tokenizer,
    model,
):
    """Resize tokenizer and embedding after adding special tokens."""
    num_new_tokens = llama_tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(llama_tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def setup_model_and_tokenizer(
    model_name,
    adapter_path,
    quantize=True,
):
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=quantize,
        llm_int8_enable_fp32_cpu_offload=True,
        # load_in_4bit=quantize,
        # bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        padding_side="right",
        pad_token=DEFAULT_PAD_TOKEN,
        use_fast=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        # low_cpu_mem_usage=True,
        # torch_dtype=torch.float16,
        # device_map={"": PartialState().process_index},
    )

    special_tokens_dict = dict()
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN

    smart_tokenizer_and_embedding_resize(
        special_tokens_dict=special_tokens_dict,
        llama_tokenizer=tokenizer,
        model=model,
    )

    # Load the adapter
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        is_trainable=True,
        adapter_name="train_dpo",
    )

    model.load_adapter(adapter_path, adapter_name="reference")

    return model, tokenizer


def setup_dataset(dataset_path):
    data = datasets.Dataset.load_from_disk(dataset_path)
    train_val_split = data.train_test_split(test_size=0.1)
    return train_val_split


def setup_training_args(
    dpo_model_op_path,
    run_name,
    batch_size,
    gradient_accumulation_steps,
    epochs,
):
    training_args = DPOConfig(
        output_dir=f"{dpo_model_op_path}_{run_name}",
        beta=0.5,
        model_adapter_name="train_dpo",
        ref_adapter_name="reference",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=1234,
        num_train_epochs=epochs,
        fsdp="full_shard",
        ddp_backend="nccl",
        report_to="wandb",
        run_name=run_name,
        max_length=MAX_LENGTH,
        max_prompt_length=256,
        do_eval=True,
        ddp_find_unused_parameters=False,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_steps=10,
        eval_steps=500,
        save_steps=500,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        eval_strategy="steps",
        gradient_checkpointing=False,
    )

    return training_args


def setup_dpo_trainer(
    model,
    training_args,
    tokenizer,
    train_val_split,
):
    trainer = DPOTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=None,
        args=training_args,
        train_dataset=train_val_split["train"],
        eval_dataset=train_val_split["test"],
    )
    return trainer


def run(args):
    model, tokenizer = setup_model_and_tokenizer(
        args.model_name,
        args.adapter_path,
        args.quantize,
    )

    train_val_split = setup_dataset(args.dataset_path)

    training_args = setup_training_args(
        args.dpo_model_op_path,
        args.run_name,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.epochs,
    )

    trainer = setup_dpo_trainer(
        model,
        training_args,
        tokenizer,
        train_val_split,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
    )
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--quantize", type=bool, default=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--resume_from_checkpoint",
        type=bool,
        default=False,
    )
    parser.add_argument(
        "--dpo_model_op_path",
        type=str,
        default="model_checkpoints",
    )

    args = parser.parse_args()
    run(args)
