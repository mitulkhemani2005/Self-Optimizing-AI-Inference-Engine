import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


BASE_MODEL = "prajjwal1/bert-tiny"
BASE_REVISION = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
MODEL_NAME = "Bert-Tiny-Task-Classification-Model"
TRAIN_DIR = Path(__file__).resolve().parent
DATA_DIR = TRAIN_DIR / "data"
EXPORT_DIR = TRAIN_DIR / "model" / MODEL_NAME
CHECKPOINT_DIR = TRAIN_DIR / "model" / "checkpoints"
SPLITS = ("train", "validation", "test", "challenge")
MAX_LENGTH = 256
SEED = 42


def classification_metrics(prediction):
    logits, labels = prediction
    predicted = logits.argmax(axis=-1)
    metrics = {"accuracy": float(np.mean(predicted == labels))}
    class_scores = []
    for label in range(logits.shape[-1]):
        actual = labels == label
        selected = predicted == label
        correct = np.count_nonzero(actual & selected)
        support = np.count_nonzero(actual)
        predicted_count = np.count_nonzero(selected)
        metrics[f"recall_class_{label}"] = float(correct / max(support, 1))
        class_scores.append(2 * correct / max(support + predicted_count, 1))
    metrics["macro_f1"] = float(np.mean(class_scores))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT Tiny to classify prompt difficulty for Cortex AI.")
    parser.add_argument("--load-only", action="store_true", help="Load and validate the base model.")
    parser.add_argument("--output-dir", type=Path, default=EXPORT_DIR, help="Directory for the model export.")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()

    label_map = json.loads((DATA_DIR / "label_map.json").read_text(encoding="utf-8"))
    id2label = {int(key): value for key, value in label_map["id2label"].items()}
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, token=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        token=False,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label_map["label2id"],
    )
    use_cuda = torch.cuda.is_available()
    if args.load_only:
        device = torch.device("cuda" if use_cuda else "cpu")
        model.to(device).eval()
        with (DATA_DIR / "validation.csv").open(encoding="utf-8", newline="") as source:
            row = next(csv.DictReader(source))
        inputs = tokenizer(
            row["prompt"], truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits
        if logits.shape != (1, len(id2label)) or not torch.isfinite(logits).all().item():
            raise RuntimeError("The model did not produce a finite score for each class.")
        device_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
        print(f"Model loaded on {device_name}. Forward pass shape: {tuple(logits.shape)}.", flush=True)
        return

    dataset = load_dataset(
        "csv", data_files={split: str(DATA_DIR / f"{split}.csv") for split in SPLITS}
    )
    model_inputs = dataset.select_columns(["prompt", "label_id"]).rename_column("label_id", "labels")

    def tokenize(batch):
        return tokenizer(batch["prompt"], truncation=True, max_length=MAX_LENGTH)

    tokenized = DatasetDict({
        split: rows.map(tokenize, batched=True, remove_columns=["prompt"])
        for split, rows in model_inputs.items()
    })
    dataset_sizes = {split: len(rows) for split, rows in tokenized.items()}
    print(f"Dataset sizes: {dataset_sizes}", flush=True)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.checkpoint_dir),
            num_train_epochs=3,
            learning_rate=5e-5,
            weight_decay=0.01,
            warmup_ratio=0.06,
            per_device_train_batch_size=128 if use_cuda else 32,
            per_device_eval_batch_size=128 if use_cuda else 32,
            bf16=use_cuda and torch.cuda.is_bf16_supported(),
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_steps=100,
            seed=SEED,
            report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if use_cuda else None),
        compute_metrics=classification_metrics,
    )
    checkpoint = str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    trainer.train(resume_from_checkpoint=checkpoint)
    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    challenge_metrics = trainer.evaluate(tokenized["challenge"], metric_key_prefix="challenge")
    trainer.save_model(str(args.output_dir))
    metrics = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "label2id": label_map["label2id"],
        "max_length": MAX_LENGTH,
        "split_examples": dataset_sizes,
        "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
        "best_validation_macro_f1": trainer.state.best_metric,
        "training_epochs_completed": trainer.state.epoch,
        **{key: value for key, value in test_metrics.items() if key.startswith("test_")},
        **{key: value for key, value in challenge_metrics.items() if key.startswith("challenge_")},
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    label_rows = "\n".join(
        f"| {index} | `{label}` | {test_metrics[f'test_recall_class_{index}']:.2%} | "
        f"{challenge_metrics[f'challenge_recall_class_{index}']:.2%} |"
        for index, label in sorted(id2label.items())
    )
    card = f"""---
license: mit
base_model: {BASE_MODEL}
library_name: transformers
pipeline_tag: text-classification
language:
- en
tags:
- difficulty-classification
---

# {MODEL_NAME}

This BERT Tiny classifier labels an English prompt `easy`, `medium`, or `hard` based on the reasoning and work required. Tokenize the prompt as a single sequence with `truncation=True` and `max_length={MAX_LENGTH}`.

| ID | Difficulty | Synthetic test recall | Challenge recall |
| --- | --- | ---: | ---: |
{label_rows}

The model trained on {len(tokenized['train']):,} examples. Validation macro F1 on {len(tokenized['validation']):,} examples selected the checkpoint.

| Evaluation split | Examples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Synthetic test | {len(tokenized['test']):,} | {test_metrics['test_accuracy']:.2%} | {test_metrics['test_macro_f1']:.4f} |
| Authored challenge | {len(tokenized['challenge']):,} | {challenge_metrics['challenge_accuracy']:.2%} | {challenge_metrics['challenge_macro_f1']:.4f} |

The synthetic splits use rule-based labels and can share task templates across topic groups. The separate challenge prompts use author-assigned labels. The scores measure agreement with those labels.
"""
    (args.output_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Exported model and tokenizer to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
