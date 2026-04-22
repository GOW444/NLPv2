"""Dataset preparation script for future use."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import load_config
from src.preprocessing import prepare_source_text
from src.vocab import Vocabulary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare discharge simplifier data artifacts.")
    parser.add_argument("--config", default=None, help="Optional JSON config override.")
    parser.add_argument(
        "--dataset-name",
        default="medalpaca/medical_meadow_medical_flashcards",
        help="Hugging Face dataset identifier.",
    )
    parser.add_argument("--output-dir", default=None, help="Override the processed output directory.")
    parser.add_argument("--max-examples", type=int, default=None, help="Optional row cap for quick experiments.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for data splits.")
    return parser.parse_args()


def _require_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("The `datasets` package is required to run prepare_data.py") from exc
    return load_dataset


def _dataset_to_rows(dataset_split) -> list[dict]:
    rows: list[dict] = []
    for item in dataset_split:
        if not all(key in item for key in ("note", "answer", "task")):
            continue
        rows.append(
            {
                "note": item["note"],
                "question": item.get("question", ""),
                "answer": item["answer"],
                "task": item["task"],
            }
        )
    return rows


def _collect_vocab_texts(rows: list[dict]) -> list[str]:
    texts: list[str] = []
    for row in rows:
        src_text = prepare_source_text(row["note"], row.get("question"), row["task"])
        texts.extend([src_text, row["answer"]])
    return texts


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir or config["paths"]["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    load_dataset = _require_datasets()
    dataset = load_dataset(args.dataset_name)
    if hasattr(dataset, "keys") and "train" in dataset.keys():
        train_split = dataset["train"]
    else:
        train_split = dataset

    relevant_tasks = set(config["data"]["relevant_tasks"])
    filtered = train_split.filter(lambda row: row["task"] in relevant_tasks)
    if args.max_examples:
        filtered = filtered.select(range(min(args.max_examples, len(filtered))))

    split = filtered.train_test_split(test_size=0.2, seed=args.seed)
    val_test = split["test"].train_test_split(test_size=0.5, seed=args.seed)

    train_rows = _dataset_to_rows(split["train"])
    val_rows = _dataset_to_rows(val_test["train"])
    test_rows = _dataset_to_rows(val_test["test"])

    vocab = Vocabulary(min_freq=config["data"]["min_word_freq"])
    vocab.build(_collect_vocab_texts(train_rows))
    vocab.save(str(output_dir / "vocab.json"))

    torch.save(train_rows, output_dir / "train.pt")
    torch.save(val_rows, output_dir / "val.pt")
    torch.save(test_rows, output_dir / "test.pt")

    print(f"Saved {len(train_rows)} train rows, {len(val_rows)} val rows, {len(test_rows)} test rows to {output_dir}")


if __name__ == "__main__":
    main()
