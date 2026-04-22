"""Training loop for the from-scratch Transformer simplifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.dataset import DischargeSummaryDataset, collate_fn, load_serialized_split
from src.embeddings import maybe_load_glove
from src.evaluate import evaluate_model
from src.factory import build_transformer_model
from src.utils import AverageMeter, count_parameters, ensure_dir, get_device, save_checkpoint, set_seed
from src.vocab import Vocabulary


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, pad_idx: int, smoothing: float = 0.1) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            smooth = torch.full_like(pred, self.smoothing / max(1, self.vocab_size - 2))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            smooth[:, self.pad_idx] = 0
            smooth[target == self.pad_idx] = 0
        return torch.nn.functional.kl_div(torch.log_softmax(pred, dim=-1), smooth, reduction="batchmean")


def train_epoch(model, dataloader, optimizer, criterion, clip: float, device: torch.device, scheduler=None) -> float:
    model.train()
    loss_meter = AverageMeter()

    for src, tgt, _, _ in tqdm(dataloader, desc="train", leave=False):
        src = src.to(device)
        tgt = tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        optimizer.zero_grad()
        logits = model(src, tgt_input)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_meter.update(loss.item(), n=src.size(0))

    return loss_meter.avg


@torch.no_grad()
def evaluate_epoch(model, dataloader, criterion, device: torch.device) -> float:
    model.eval()
    loss_meter = AverageMeter()

    for src, tgt, _, _ in tqdm(dataloader, desc="val-loss", leave=False):
        src = src.to(device)
        tgt = tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        logits = model(src, tgt_input)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
        loss_meter.update(loss.item(), n=src.size(0))

    return loss_meter.avg


def _build_loader(rows, vocab, config, shuffle: bool) -> DataLoader:
    dataset = DischargeSummaryDataset(
        rows,
        vocab=vocab,
        max_src=config["data"]["max_src_len"],
        max_tgt=config["data"]["max_tgt_len"],
    )
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=config["training"]["num_workers"],
        collate_fn=collate_fn,
    )


def _require_training_files(processed_dir: Path) -> None:
    required = [processed_dir / "train.pt", processed_dir / "val.pt", processed_dir / "vocab.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing training artifacts. Run `python -m src.prepare_data` once the dataset is available.\n"
            + "\n".join(missing)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the discharge summary simplifier.")
    parser.add_argument("--config", default=None, help="Optional JSON config override.")
    parser.add_argument("--device", default=None, help="Device override, e.g. cpu or cuda.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    processed_dir = Path(config["paths"]["processed_dir"])
    checkpoint_dir = ensure_dir(config["paths"]["checkpoint_dir"])
    _require_training_files(processed_dir)

    set_seed(config["training"]["seed"])
    device = get_device(args.device)

    vocab = Vocabulary.load(str(processed_dir / "vocab.json"))
    train_rows = load_serialized_split(str(processed_dir / "train.pt"))
    val_rows = load_serialized_split(str(processed_dir / "val.pt"))

    pretrained_embeddings = maybe_load_glove(
        config["paths"]["glove_path"],
        vocab=vocab,
        embed_dim=config["model"]["embed_dim"],
        seed=config["training"]["seed"],
    )

    train_loader = _build_loader(train_rows, vocab, config, shuffle=True)
    val_loader = _build_loader(val_rows, vocab, config, shuffle=False)

    model = build_transformer_model(
        vocab_size=len(vocab),
        config=config,
        pretrained_embeddings=pretrained_embeddings,
    ).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")

    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config["training"]["lr"],
        steps_per_epoch=max(1, len(train_loader)),
        epochs=config["training"]["epochs"],
        pct_start=config["training"]["warmup_pct"],
    )
    criterion = LabelSmoothingLoss(
        vocab_size=len(vocab),
        pad_idx=0,
        smoothing=config["training"]["label_smoothing"],
    )

    best_score = float("-inf")
    selection_metric = config["training"]["selection_metric"].lower()

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            clip=config["training"]["clip"],
            device=device,
            scheduler=scheduler,
        )
        val_loss = evaluate_epoch(model=model, dataloader=val_loader, criterion=criterion, device=device)

        metrics = {"val_loss": val_loss}
        if selection_metric == "rouge_l":
            generation_metrics = evaluate_model(
                model=model,
                dataloader=val_loader,
                vocab=vocab,
                device=device,
                config=config,
                max_batches=config["training"]["max_val_generation_batches"],
                compute_semantic=False,
            )
            metrics.update(generation_metrics)
            score = metrics["ROUGE-L"]
        else:
            score = -val_loss

        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} score={score:.4f}")

        if score > best_score:
            best_score = score
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config,
                    "metrics": metrics,
                },
                checkpoint_dir / "best_model.pt",
            )
            print(f"Saved new best checkpoint to {checkpoint_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
