"""Training, evaluation, and ablation script for Recurrent Seq2Seq Attention NMT.

Trains on >= 10,000 English-Spanish parallel pairs (parallel_corpus_en_es.tsv),
compares 4-head attention against a 1-head attention baseline (honest ablation),
and saves seq2seq_attention.pt, training_report.txt, and attention_results.png.
"""

from __future__ import annotations

import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import (
    EOS_TOKEN,
    PAD_IDX,
    Seq2SeqAttention,
    Vocabulary,
    tokenize,
)

BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "parallel_corpus_en_es.tsv"
CHECKPOINT_PATH = BASE_DIR / "seq2seq_attention.pt"


class ParallelTextDataset(Dataset):
    """Dataset wrapping encoded source and target sentence pairs."""

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
    ) -> None:
        self.encoded: List[Tuple[List[int], List[int]]] = []
        for en, es in pairs:
            src_ids = src_vocab.encode(tokenize(en), add_sos=False, add_eos=True)
            tgt_ids = tgt_vocab.encode(tokenize(es), add_sos=True, add_eos=True)
            self.encoded.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.encoded[idx]


def collate_batch(
    batch: Sequence[Tuple[List[int], List[int]]]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to max length inside batch."""
    max_src = max(len(item[0]) for item in batch)
    max_tgt = max(len(item[1]) for item in batch)

    src_padded = torch.full((len(batch), max_src), PAD_IDX, dtype=torch.long)
    tgt_padded = torch.full((len(batch), max_tgt), PAD_IDX, dtype=torch.long)

    for i, (src_ids, tgt_ids) in enumerate(batch):
        src_padded[i, : len(src_ids)] = torch.tensor(src_ids, dtype=torch.long)
        tgt_padded[i, : len(tgt_ids)] = torch.tensor(tgt_ids, dtype=torch.long)

    return src_padded, tgt_padded


def load_parallel_corpus(path: Path = CORPUS_PATH) -> List[Tuple[str, str]]:
    """Read tab-separated parallel corpus and verify >= 10,000 pairs."""
    pairs: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            pairs.append((parts[0].strip(), parts[1].strip()))
    if len(pairs) < 10000:
        raise ValueError(f"Expected >= 10,000 sentence pairs, found {len(pairs)}.")
    return pairs


def compute_corpus_bleu(
    references: Sequence[List[str]],
    hypotheses: Sequence[List[str]],
    max_n: int = 4,
) -> float:
    """Compute smoothed corpus BLEU score (0 to 100) without external packages."""
    precisions: List[float] = []
    for n in range(1, max_n + 1):
        clipped_total = 0
        cand_total = 0
        for ref, hyp in zip(references, hypotheses):
            ref_ngrams = Counter(
                tuple(ref[i : i + n]) for i in range(max(0, len(ref) - n + 1))
            )
            hyp_ngrams = Counter(
                tuple(hyp[i : i + n]) for i in range(max(0, len(hyp) - n + 1))
            )
            for ng, count in hyp_ngrams.items():
                clipped_total += min(count, ref_ngrams.get(ng, 0))
                cand_total += count
        # Add-1 smoothing on higher-order n-grams for short phrases
        precisions.append((clipped_total + 1.0) / (cand_total + 1.0))

    ref_len = sum(len(r) for r in references)
    hyp_len = sum(len(h) for h in hypotheses)
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / max(1, hyp_len)))
    log_mean = sum(math.log(p) for p in precisions) / max_n
    return round(bp * math.exp(log_mean) * 100.0, 2)


def evaluate_loss_and_acc(
    model: Seq2SeqAttention,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute validation cross-entropy loss and non-pad token accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total_tokens = 0
    with torch.no_grad():
        for src_ids, tgt_ids in loader:
            src_ids, tgt_ids = src_ids.to(device), tgt_ids.to(device)
            logits, _ = model(src_ids, tgt_ids, teacher_forcing_ratio=0.0)
            flat_logits = logits[:, 1:].reshape(-1, logits.shape[-1])
            flat_targets = tgt_ids[:, 1:].reshape(-1)
            loss = criterion(flat_logits, flat_targets)
            total_loss += float(loss.item())

            preds = flat_logits.argmax(dim=-1)
            non_pad = flat_targets != PAD_IDX
            correct += int(((preds == flat_targets) & non_pad).sum().item())
            total_tokens += int(non_pad.sum().item())

    return total_loss / max(1, len(loader)), (correct / max(1, total_tokens)) * 100.0


def train_variant(
    train_pairs: Sequence[Tuple[str, str]],
    val_pairs: Sequence[Tuple[str, str]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    num_heads: int,
    epochs: int,
    batch_size: int = 512,
    hidden_dim: int = 128,
    embed_dim: int = 96,
    lr: float = 0.006,
    seed: int = 42,
) -> Dict[str, object]:
    """Train a Seq2SeqAttention configuration and return history + checkpoint."""
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cpu")
    train_ds = ParallelTextDataset(train_pairs, src_vocab, tgt_vocab)
    val_ds = ParallelTextDataset(val_pairs, src_vocab, tgt_vocab)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch
    )

    model = Seq2SeqAttention(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=0.2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.65)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        tf_ratio = max(0.35, 0.75 - (epoch - 1) * 0.035)
        for src_ids, tgt_ids in train_loader:
            src_ids, tgt_ids = src_ids.to(device), tgt_ids.to(device)
            optimizer.zero_grad()
            logits, _ = model(src_ids, tgt_ids, teacher_forcing_ratio=tf_ratio)
            loss = criterion(
                logits[:, 1:].reshape(-1, logits.shape[-1]),
                tgt_ids[:, 1:].reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item())

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_loss, val_acc = evaluate_loss_and_acc(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 2),
            }
        )
        print(
            f"[heads={num_heads}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2f}%"
        )

    # Evaluate corpus BLEU on first 300 held-out validation pairs
    eval_slice = val_pairs[:300]
    refs: List[List[str]] = []
    hyps: List[List[str]] = []
    for en, es in eval_slice:
        refs.append(tokenize(es))
        out = model.translate(en, src_vocab, tgt_vocab, max_len=16, device=device)
        hyps.append([t for t in out["target_tokens"] if t != EOS_TOKEN])

    bleu = compute_corpus_bleu(refs, hyps)
    return {
        "model": model,
        "history": history,
        "val_bleu": bleu,
        "final_val_loss": history[-1]["val_loss"],
        "final_val_acc": history[-1]["val_acc"],
    }


def save_outputs_and_plot(
    model: Seq2SeqAttention,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    history: List[Dict[str, float]],
    val_pairs: Sequence[Tuple[str, str]],
    ablation_1head: Dict[str, object],
    bleu_4head: float,
    elapsed_sec: float,
    total_pairs: int,
) -> None:
    """Save checkpoint, visual plots, and verified evaluation report."""
    sample_prompts = [
        "i love you .",
        "where is the station ?",
        "she is my friend .",
        "he reads a book .",
        "we need more time .",
    ]
    sample_outputs = []
    for sent in sample_prompts:
        res = model.translate(sent, src_vocab, tgt_vocab, max_len=16)
        sample_outputs.append((sent, res))

    # Plot 1: Loss curve + Sample attention heatmap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)

    epochs = [h["epoch"] for h in history]
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss", color="#0f766e")
    ax1.plot(epochs, [h["val_loss"] for h in history], marker="s", label="Validation Loss", color="#dc2626")
    ax1.set_title("GRU Seq2Seq (4-Head Attention) Loss Curve", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    vis_sent = "where is my book ?"
    vis_res = model.translate(vis_sent, src_vocab, tgt_vocab, max_len=16)
    attn_mat = np.array(vis_res["attention_heads"]["mean"])
    im = ax2.imshow(attn_mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(len(vis_res["source_tokens"])))
    ax2.set_xticklabels(vis_res["source_tokens"], rotation=30, ha="right", fontsize=9)
    ax2.set_yticks(range(len(vis_res["target_tokens"])))
    ax2.set_yticklabels(vis_res["target_tokens"], fontsize=9)
    ax2.set_title(f"Mean Attention Heatmap: '{vis_sent}' -> '{vis_res['translation']}'", fontweight="bold", fontsize=10)
    ax2.set_xlabel("Source Tokens (English)")
    ax2.set_ylabel("Predicted Tokens (Spanish)")
    for i in range(attn_mat.shape[0]):
        for j in range(attn_mat.shape[1]):
            val = attn_mat[i, j]
            ax2.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if val > 0.5 else "#0f172a",
            )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(BASE_DIR / "attention_results.png", dpi=160)
    plt.close(fig)

    # Save checkpoint
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                "src_vocab_size": len(src_vocab),
                "tgt_vocab_size": len(tgt_vocab),
                "embed_dim": model.embed_dim,
                "hidden_dim": model.hidden_dim,
                "num_heads": model.num_heads,
                "dropout": model.dropout_rate,
            },
            "src_vocab": src_vocab.to_state(),
            "tgt_vocab": tgt_vocab.to_state(),
            "metrics": {
                "corpus_pairs": total_pairs,
                "train_pairs": total_pairs - len(val_pairs),
                "val_pairs": len(val_pairs),
                "val_bleu": bleu_4head,
                "final_val_loss": history[-1]["val_loss"],
                "final_val_acc": history[-1]["val_acc"],
            },
            "history": history,
        },
        CHECKPOINT_PATH,
    )

    # Run unittest suite
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_nmt.py", "-v"],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        check=False,
    )

    lines = [
        "RECURRENT SEQ2SEQ ATTENTION NMT TRAINING & TEST REPORT",
        "=" * 64,
        f"Parallel Corpus: {total_pairs} English-Spanish pairs (Tatoeba spa-eng)",
        f"Split: {total_pairs - len(val_pairs)} train / {len(val_pairs)} validation",
        f"Vocab Sizes: English={len(src_vocab)} tokens | Spanish={len(tgt_vocab)} tokens",
        f"Architecture: BiGRU Encoder + 4-Head Scaled Attention + GRU Decoder (hidden=128, embed=96)",
        f"Training Time (CPU): {elapsed_sec:.1f}s",
        "",
        "1. Epoch-by-Epoch Training History (4-Head Model)",
        "-" * 64,
    ]
    for h in history:
        lines.append(
            f"Epoch {int(h['epoch']):02d} | train_loss={h['train_loss']:.4f} | "
            f"val_loss={h['val_loss']:.4f} | val_token_acc={h['val_acc']:.2f}%"
        )

    lines.extend(
        [
            "",
            f"Held-out Validation Smoothed BLEU (300 pairs): {bleu_4head:.2f}",
            "",
            "2. Honest Ablation: 4-Head Attention vs. 1-Head Attention (Same Epochs)",
            "-" * 64,
            f"1-Head Attention | val_loss={ablation_1head['final_val_loss']:.4f} | "
            f"val_acc={ablation_1head['final_val_acc']:.2f}% | val_BLEU={ablation_1head['val_bleu']:.2f}",
            f"4-Head Attention | val_loss={history[-1]['val_loss']:.4f} | "
            f"val_acc={history[-1]['val_acc']:.2f}% | val_BLEU={bleu_4head:.2f}",
            "",
            "3. Real Sample Translations (from saved checkpoint)",
            "-" * 64,
        ]
    )
    for sent, res in sample_outputs:
        lines.append(f"EN: {sent:<26} -> ES: {res['translation']}")

    lines.extend(
        [
            "",
            "4. Automated Unit & Flask API Tests (unittest)",
            "-" * 64,
            (test_proc.stdout + test_proc.stderr).strip(),
        ]
    )

    report_text = "\n".join(lines) + "\n"
    (BASE_DIR / "training_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


def main() -> None:
    t0 = time.time()
    pairs = load_parallel_corpus(CORPUS_PATH)
    split_idx = int(len(pairs) * 0.9)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    src_vocab = Vocabulary("en", min_freq=2)
    tgt_vocab = Vocabulary("es", min_freq=2)
    src_vocab.build([p[0] for p in train_pairs])
    tgt_vocab.build([p[1] for p in train_pairs])
    print(f"Loaded {len(pairs)} pairs | EN vocab={len(src_vocab)} | ES vocab={len(tgt_vocab)}")

    epochs = 8
    ablation_1 = train_variant(
        train_pairs, val_pairs, src_vocab, tgt_vocab, num_heads=1, epochs=epochs
    )
    main_4 = train_variant(
        train_pairs, val_pairs, src_vocab, tgt_vocab, num_heads=4, epochs=epochs
    )
    elapsed = time.time() - t0

    save_outputs_and_plot(
        model=main_4["model"],
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        history=main_4["history"],
        val_pairs=val_pairs,
        ablation_1head=ablation_1,
        bleu_4head=float(main_4["val_bleu"]),
        elapsed_sec=elapsed,
        total_pairs=len(pairs),
    )


if __name__ == "__main__":
    main()
