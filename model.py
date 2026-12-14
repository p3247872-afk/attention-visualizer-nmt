"""Recurrent Sequence-to-Sequence model with Multi-Head Attention in PyTorch.

Implements a bidirectional GRU encoder, multi-head scaled attention over
encoder states, and a GRU decoder that returns per-head attention maps for
interactive visualization.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


def normalize_text(text: str) -> str:
    """Normalize accents, pad punctuation, and lowercase text for tokenization."""
    stripped = "".join(
        ch
        for ch in unicodedata.normalize("NFD", text.lower().strip())
        if unicodedata.category(ch) != "Mn"
    )
    spaced = re.sub(r"([?.!,¿¡])", r" \1 ", stripped)
    cleaned = re.sub(r"[^a-zA-Z?.!,¿¡\s]+", " ", spaced)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> List[str]:
    """Normalize and split a sentence into word/punctuation tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []


class Vocabulary:
    """Bidirectional token-to-index vocabulary with frequency thresholding."""

    def __init__(self, name: str, min_freq: int = 2) -> None:
        self.name = name
        self.min_freq = min_freq
        self.token2idx: Dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx2token: List[str] = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

    def build(self, sentences: Sequence[str]) -> None:
        counts: Counter[str] = Counter()
        for sent in sentences:
            counts.update(tokenize(sent))
        for token, freq in sorted(counts.items()):
            if freq >= self.min_freq and token not in self.token2idx:
                self.token2idx[token] = len(self.idx2token)
                self.idx2token.append(token)

    def encode(
        self, tokens: Sequence[str], add_sos: bool = False, add_eos: bool = True
    ) -> List[int]:
        ids = [self.token2idx.get(tok, UNK_IDX) for tok in tokens]
        if add_sos:
            ids = [SOS_IDX] + ids
        if add_eos:
            ids = ids + [EOS_IDX]
        return ids

    def decode(self, indices: Sequence[int]) -> List[str]:
        return [
            self.idx2token[idx] if 0 <= idx < len(self.idx2token) else UNK_TOKEN
            for idx in indices
        ]

    def __len__(self) -> int:
        return len(self.idx2token)

    def to_state(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "min_freq": self.min_freq,
            "idx2token": self.idx2token,
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "Vocabulary":
        vocab = cls(name=state["name"], min_freq=state.get("min_freq", 2))
        vocab.idx2token = list(state["idx2token"])
        vocab.token2idx = {tok: idx for idx, tok in enumerate(vocab.idx2token)}
        return vocab


class GRUEncoder(nn.Module):
    """Bidirectional GRU encoder producing contextual token states."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.memory_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.init_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self, src_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src_ids))
        outputs, hidden = self.gru(embedded)
        # hidden shape: (2, batch, hidden_dim) -> concat forward & backward
        cat_hidden = torch.cat((hidden[0], hidden[1]), dim=-1)
        dec_init = torch.tanh(self.init_proj(cat_hidden)).unsqueeze(0)
        enc_memory = torch.tanh(self.memory_proj(outputs))
        return enc_memory, dec_init


class MultiHeadAttention(nn.Module):
    """Multi-head scaled attention exposing per-head weights over source tokens."""

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attention context and per-head weights.

        Args:
            dec_hidden: (batch, hidden_dim)
            enc_memory: (batch, src_len, hidden_dim)
            src_mask: bool tensor (batch, src_len) where True = valid token

        Returns:
            context: (batch, hidden_dim)
            head_weights: (batch, num_heads, src_len)
        """
        batch_size, src_len, _ = enc_memory.shape

        q = self.q_proj(dec_hidden).view(batch_size, self.num_heads, 1, self.head_dim)
        k = (
            self.k_proj(enc_memory)
            .view(batch_size, src_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(enc_memory)
            .view(batch_size, src_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / math.sqrt(
            self.head_dim
        )
        # Mask padded positions before softmax
        mask_expanded = src_mask.unsqueeze(1).expand(-1, self.num_heads, -1)
        scores = scores.masked_fill(~mask_expanded, -1e9)
        head_weights = F.softmax(scores, dim=-1)

        attended = torch.matmul(head_weights.unsqueeze(2), v).squeeze(2)
        concat = attended.reshape(batch_size, self.hidden_dim)
        context = self.out_proj(concat)
        return context, head_weights


class AttentionDecoder(nn.Module):
    """Recurrent GRU decoder conditioned on Multi-Head Attention context."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.attention = MultiHeadAttention(hidden_dim=hidden_dim, num_heads=num_heads)
        self.gru = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(embed_dim + hidden_dim * 2, vocab_size)

    def forward_step(
        self,
        token_id: torch.Tensor,
        dec_hidden: torch.Tensor,
        enc_memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(token_id)).unsqueeze(1)
        context, head_weights = self.attention(
            dec_hidden.squeeze(0), enc_memory, src_mask
        )
        gru_input = torch.cat((embedded, context.unsqueeze(1)), dim=-1)
        gru_out, next_hidden = self.gru(gru_input, dec_hidden)
        combined = torch.cat(
            (gru_out.squeeze(1), context, embedded.squeeze(1)), dim=-1
        )
        logits = self.fc_out(combined)
        return logits, next_hidden, head_weights


class Seq2SeqAttention(nn.Module):
    """End-to-end Recurrent Encoder-Decoder with Multi-Head Attention."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout

        self.encoder = GRUEncoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.decoder = AttentionDecoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run teacher-forced or autoregressive training pass."""
        batch_size, tgt_len = tgt_ids.shape
        src_mask = src_ids != PAD_IDX
        enc_memory, dec_hidden = self.encoder(src_ids)

        outputs = torch.zeros(
            batch_size, tgt_len, self.tgt_vocab_size, device=src_ids.device
        )
        attn_history = torch.zeros(
            batch_size, tgt_len, self.num_heads, src_ids.shape[1], device=src_ids.device
        )

        cur_token = tgt_ids[:, 0]
        for step in range(1, tgt_len):
            logits, dec_hidden, head_weights = self.decoder.forward_step(
                cur_token, dec_hidden, enc_memory, src_mask
            )
            outputs[:, step] = logits
            attn_history[:, step] = head_weights

            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            cur_token = tgt_ids[:, step] if use_teacher else top1

        return outputs, attn_history

    @torch.no_grad()
    def translate(
        self,
        sentence: str,
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 20,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Translate an input sentence and return per-head attention matrices."""
        self.eval()
        dev = device or next(self.parameters()).device
        raw_tokens = tokenize(sentence)
        if not raw_tokens:
            raise ValueError("Input sentence must contain at least one word.")

        oov_tokens = [
            tok for tok in raw_tokens if tok not in src_vocab.token2idx
        ]
        src_encoded = src_vocab.encode(raw_tokens, add_sos=False, add_eos=True)
        src_display_tokens = raw_tokens + [EOS_TOKEN]

        src_tensor = torch.tensor([src_encoded], dtype=torch.long, device=dev)
        src_mask = src_tensor != PAD_IDX
        enc_memory, dec_hidden = self.encoder(src_tensor)

        cur_token = torch.tensor([SOS_IDX], dtype=torch.long, device=dev)
        generated_tokens: List[str] = []
        per_step_heads: List[torch.Tensor] = []

        for _ in range(max_len):
            logits, dec_hidden, head_weights = self.decoder.forward_step(
                cur_token, dec_hidden, enc_memory, src_mask
            )
            next_id = int(logits.argmax(dim=-1).item())
            next_tok = tgt_vocab.idx2token[next_id]
            per_step_heads.append(head_weights.squeeze(0).cpu())
            generated_tokens.append(next_tok)
            if next_id == EOS_IDX:
                break
            cur_token = torch.tensor([next_id], dtype=torch.long, device=dev)

        if not per_step_heads:
            per_step_heads.append(
                torch.zeros(self.num_heads, len(src_display_tokens))
            )

        # Shape: (tgt_len, num_heads, src_len)
        stacked = torch.stack(per_step_heads, dim=0)
        mean_matrix = stacked.mean(dim=1)

        head_dict: Dict[str, List[List[float]]] = {
            "mean": [
                [round(float(val), 4) for val in row]
                for row in mean_matrix.tolist()
            ]
        }
        for head_idx in range(self.num_heads):
            head_mat = stacked[:, head_idx, :]
            head_dict[f"head_{head_idx + 1}"] = [
                [round(float(val), 4) for val in row]
                for row in head_mat.tolist()
            ]

        clean_words = [t for t in generated_tokens if t != EOS_TOKEN]
        translation_text = " ".join(clean_words)
        translation_text = re.sub(r"\s+([?.!,])", r"\1", translation_text)

        return {
            "source_tokens": src_display_tokens,
            "target_tokens": generated_tokens,
            "translation": translation_text,
            "attention_heads": head_dict,
            "num_heads": self.num_heads,
            "oov_tokens": oov_tokens,
        }
