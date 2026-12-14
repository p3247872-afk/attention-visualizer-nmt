"""Lightweight Flask API and flat-directory server for the NMT Attention Visualizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from flask import Flask, Response, jsonify, request, send_from_directory

from model import Seq2SeqAttention, Vocabulary

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "seq2seq_attention.pt"

EXAMPLE_SENTENCES: List[str] = [
    "i love you .",
    "where is my book ?",
    "she is my friend .",
    "do you have a car ?",
    "we need more time .",
    "i want to go home .",
]

app = Flask(
    __name__,
    template_folder=str(BASE_DIR),
    static_folder=str(BASE_DIR),
)

_MODEL_CACHE: Optional[Tuple[Seq2SeqAttention, Vocabulary, Vocabulary, Dict[str, Any]]] = None


def get_loaded_model() -> Tuple[Seq2SeqAttention, Vocabulary, Vocabulary, Dict[str, Any]]:
    """Lazy-load and cache the trained PyTorch Seq2Seq model from disk."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            "Model checkpoint 'seq2seq_attention.pt' not found. Run train_model.py first."
        )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    src_vocab = Vocabulary.from_state(checkpoint["src_vocab"])
    tgt_vocab = Vocabulary.from_state(checkpoint["tgt_vocab"])

    model = Seq2SeqAttention(
        src_vocab_size=cfg["src_vocab_size"],
        tgt_vocab_size=cfg["tgt_vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_heads=cfg["num_heads"],
        dropout=cfg.get("dropout", 0.2),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    metrics = checkpoint.get("metrics", {})

    _MODEL_CACHE = (model, src_vocab, tgt_vocab, metrics)
    return _MODEL_CACHE


@app.route("/", methods=["GET"])
def index() -> Response:
    """Serve the flat-directory Plotly.js attention visualizer front-end."""
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/api/health", methods=["GET"])
def health_check() -> Response:
    """Return service status and loaded NMT model architecture metadata."""
    try:
        model, src_vocab, tgt_vocab, metrics = get_loaded_model()
        return jsonify(
            {
                "status": "ok",
                "architecture": "BiGRU-Encoder + MultiHead-Attention + GRU-Decoder",
                "num_heads": model.num_heads,
                "src_vocab_size": len(src_vocab),
                "tgt_vocab_size": len(tgt_vocab),
                "metrics": metrics,
            }
        )
    except FileNotFoundError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 503


@app.route("/api/examples", methods=["GET"])
def examples() -> Response:
    """Return ready-to-test English sentences."""
    return jsonify({"examples": EXAMPLE_SENTENCES})


@app.route("/api/translate", methods=["POST"])
def translate_sentence() -> Response:
    """Translate an English sentence to Spanish and return per-head attention weights."""
    payload = request.get_json(silent=True) or {}
    sentence = str(payload.get("sentence", "")).strip()
    if not sentence:
        return jsonify({"error": "Please enter an English sentence to translate."}), 400
    if len(sentence) > 200:
        return jsonify({"error": "Sentence must be 200 characters or fewer."}), 400

    try:
        max_len = int(payload.get("max_len", 20))
    except (TypeError, ValueError):
        return jsonify({"error": "max_len must be an integer."}), 400
    max_len = max(4, min(max_len, 30))

    try:
        model, src_vocab, tgt_vocab, _ = get_loaded_model()
        result = model.translate(
            sentence=sentence,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            max_len=max_len,
            device=torch.device("cpu"),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
