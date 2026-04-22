"""Model factory helpers."""

from __future__ import annotations

import torch

from src.models.complexity_classifier import SentenceComplexityClassifier
from src.models.decoder import TransformerDecoder
from src.models.encoder import TransformerEncoder
from src.models.seq2seq import TransformerSeq2Seq


def build_transformer_model(vocab_size: int, config: dict, pretrained_embeddings: torch.Tensor | None = None):
    model_cfg = config["model"]
    encoder = TransformerEncoder(
        vocab_size=vocab_size,
        embed_dim=model_cfg["embed_dim"],
        model_dim=model_cfg["model_dim"],
        ff_dim=model_cfg["ff_dim"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_encoder_layers"],
        max_positions=model_cfg["max_positions"],
        dropout=model_cfg["dropout"],
        padding_idx=0,
        pretrained_embeddings=pretrained_embeddings,
    )
    decoder = TransformerDecoder(
        vocab_size=vocab_size,
        embed_dim=model_cfg["embed_dim"],
        model_dim=model_cfg["model_dim"],
        ff_dim=model_cfg["ff_dim"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_decoder_layers"],
        max_positions=model_cfg["max_positions"],
        dropout=model_cfg["dropout"],
        padding_idx=0,
        pretrained_embeddings=pretrained_embeddings,
    )
    return TransformerSeq2Seq(
        encoder=encoder,
        decoder=decoder,
        vocab_size=vocab_size,
        pad_idx=0,
        bos_idx=2,
        eos_idx=3,
        model_dim=model_cfg["model_dim"],
    )


def build_complexity_classifier(
    vocab_size: int,
    config: dict,
    pretrained_embeddings: torch.Tensor | None = None,
):
    model_cfg = config["model"]
    return SentenceComplexityClassifier(
        vocab_size=vocab_size,
        embed_dim=model_cfg["embed_dim"],
        hidden_dim=model_cfg["classifier_hidden_dim"],
        pretrained_embeddings=pretrained_embeddings,
        dropout=model_cfg["dropout"],
        padding_idx=0,
    )
