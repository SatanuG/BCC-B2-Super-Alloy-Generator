import os
import argparse
import torch
import random
import json
from dataclasses import dataclass
from pathlib import Path
import time
import logging

import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model
from codecarbon import OfflineEmissionsTracker


logging.basicConfig(
    level=logging.INFO,
    filename=f"log/sft_{time.strftime('%Y-%m-%d_%H-%M-%S')}.log",
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="w",
)

IGNORE_INDEX = -100
MAX_LENGTH = 512
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"

os.environ["HF_HOME"] = os.getenv("HF_HOME", "hf_cache")


class SFTDataset(Dataset):
    """Supervised fine-tuning dataset wrapping tokenized text."""

    def __init__(self, tokenizer, data, max_length: int = MAX_LENGTH):
        self.tokenizer = tokenizer
        self.input = data
        self.max_length = max_length

    def accumulate(self, text: str) -> dict:
        """Tokenize a single text string."""
        tokens = self.tokenizer(
            text + self.tokenizer.eos_token,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = labels = tokens.input_ids[0]
        input_ids_lens = labels_lens = tokens.input_ids.ne(
            self.tokenizer.pad_token_id
        ).sum().item()

        return dict(
            input_ids=input_ids,
            labels=labels,
            input_ids_lens=input_ids_lens,
            labels_lens=labels_lens,
        )

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError("Index out of range")
        vals = self.input[index]
        return self.accumulate(vals)

    def __len__(self) -> int:
        return len(self.input)


@dataclass
class DataCollatorForSupervisedDataset:
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        input_ids, labels = tuple(
            [instance[key].clone().detach() for instance in instances]
            for key in ("input_ids", "labels")
        )
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: dict,
    llama_tokenizer,
    model,
) -> None:
    """Resize tokenizer and embeddings after adding special tokens."""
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


def json_fileread(filepath: str) -> dict:
    """Load a JSON file into a dictionary."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return data


def prep_data(
    filepath_pair: str,
    filepath_bcc: str,
    filepath_b2: str,
    mix_frac: float,
    mix_single_comp: bool = False,
) -> list[str]:
    """Prepare and mix pair, BCC, and B2 data."""
    bcc_dict = json_fileread(filepath_bcc)
    b2_dict = json_fileread(filepath_b2)
    pair_dict = json_fileread(filepath_pair)

    bcc_data = list(bcc_dict.values())
    b2_data = list(b2_dict.values())
    pair_data = list(pair_dict.values())

    print(f"No. of pair data: {len(pair_data)}")
    print(f"No. of bcc data: {len(bcc_data)}")
    print(f"No. of b2 data: {len(b2_data)}")

    random.shuffle(pair_data)
    random.shuffle(bcc_data)
    random.shuffle(b2_data)

    num_pair = int(mix_frac * len(pair_data))
    data = pair_data[:num_pair] + bcc_data + b2_data
    random.shuffle(data)

    return data


def setup_datasets(data: list[str], tokenizer) -> dict:
    """Split data into train/validation datasets."""
    training_split = int(0.8 * len(data))
    train_data = data[:training_split]
    val_data = data[training_split:]

    datasets = {
        "train": SFTDataset(
            tokenizer,
            train_data,
            max_length=MAX_LENGTH,
        ),
        "val": SFTDataset(
            tokenizer,
            val_data,
            max_length=MAX_LENGTH,
        ),
    }

    return datasets


def setup_training_args(args) -> TrainingArguments:
    """Configure Hugging Face TrainingArguments."""
    output_dir = args.expdir / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.debug:
        os.environ["WANDB_DISABLED"] = "True"
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"

    training_args = TrainingArguments(
        fsdp="full_shard",
        ddp_backend="nccl",
        gradient_checkpointing=False,
        ddp_find_unused_parameters=False,
        num_train_epochs=args.num_epochs,
        eval_steps=args.eval_freq,
        save_steps=args.save_freq,
        logging_steps=10,
        evaluation_strategy="steps",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.num_warmup_steps,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.grad_accum,
        output_dir=output_dir,
        run_name=args.run_name,
        report_to="wandb",
        dataloader_num_workers=8,
        remove_unused_columns=False,
    )
    return training_args


def setup_model_and_tokenizer(
    model_name: str,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    load_in_8bit: bool = True,
):
    """Load base model and tokenizer and wrap with LoRA adapters."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        padding_side="right",
        pad_token=DEFAULT_PAD_TOKEN,
        use_fast=False,
    )

    quantization_config = BitsAndBytesConfig(load_in_8bit=load_in_8bit)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
    )

    target_modules = [
        "q_proj",
        "v_proj",
    ]

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    special_tokens_dict = {}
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

    return model, tokenizer


def setup_trainer(
    model,
    tokenizer,
    training_args: TrainingArguments,
    datasets: dict,
) -> Trainer:
    """Create a Trainer instance for SFT."""
    data_collator = DataCollatorForSupervisedDataset(
        tokenizer=tokenizer,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        data_collator=data_collator,
    )

    return trainer


def main(args) -> None:
    """Run supervised fine-tuning with LoRA and emissions tracking."""
    actual_data = prep_data(
        filepath_pair="data/sft_data/processed/combined_pairs.json",
        filepath_bcc="data/sft_data/processed/bcc.json",
        filepath_b2="data/sft_data/processed/b2.json",
        mix_frac=1.0,
        mix_single_comp=True,
    )

    training_args = setup_training_args(args)

    model, tokenizer = setup_model_and_tokenizer(
        args.model_name,
        args.lora_rank,
        args.lora_alpha,
        args.lora_dropout,
        args.fp8,
    )

    datasets = setup_datasets(actual_data, tokenizer)
    trainer = setup_trainer(model, tokenizer, training_args, datasets)

    logging.info(f"Model: {args.model_name}")
    logging.info(f"Rank: {args.lora_rank}")
    logging.info(f"Alpha: {args.lora_alpha}")
    logging.info(f"Dropout: {args.lora_dropout}")
    logging.info(f"Batch size: {args.batch_size}")
    logging.info(f"Learning rate: {args.lr}")
    logging.info(f"Weight decay: {args.weight_decay}")
    logging.info(f"Num epochs: {args.num_epochs}")
    logging.info(f"Grad accum: {args.grad_accum}")
    logging.info(f"Eval freq: {args.eval_freq}")
    logging.info(f"Save freq: {args.save_freq}")
    logging.info(f"Run name: {args.run_name}")
    logging.info(f"Exp dir: {args.expdir}")
    logging.info(f"Debug: {args.debug}")
    logging.info(f"FP8 (8-bit): {args.fp8}")
    logging.info(f"Num warmup steps: {args.num_warmup_steps}")
    logging.info(f"LR scheduler: {args.lr_scheduler}")

    with OfflineEmissionsTracker() as tracker:
        if args.resume_dir is not None:
            trainer.train(resume_from_checkpoint=True)
        else:
            trainer.train()

    # logging.info(f"CO2 footprint: {tracker.emissions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument(
        "--expdir",
        type=Path,
        default=Path("model_checkpoints"),
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
    )
    parser.add_argument("--fp8", action="store_true", default=True)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num-epochs", dest="num_epochs", type=int, default=5)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=2)
    parser.add_argument("--grad-accum", dest="grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", dest="lr_scheduler", type=str, default="cosine")
    parser.add_argument(
        "--num-warmup-steps",
        dest="num_warmup_steps",
        type=int,
        default=100,
    )
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)
    parser.add_argument("--eval-freq", dest="eval_freq", type=int, default=500)
    parser.add_argument("--save-freq", dest="save_freq", type=int, default=500)
    parser.add_argument("--w-attributes", type=int, default=1)
    parser.add_argument(
        "--resume-dir",
        dest="resume_dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--debug", action="store_true", default=False)

    args = parser.parse_args()

    start_time = time.time()
    main(args)
    logging.info(f"Total time taken: {time.time() - start_time}")
