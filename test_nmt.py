"""Unit and integration tests for model.py and app.py using stdlib unittest."""

from __future__ import annotations

import unittest

import torch

from app import app
from model import PAD_IDX, Seq2SeqAttention, Vocabulary, tokenize


class TestSeq2SeqAttentionModel(unittest.TestCase):
    """Unit tests for tokenization, multi-head attention shapes, and translation."""

    def test_vocabulary_build_and_encode(self) -> None:
        vocab = Vocabulary("en", min_freq=2)
        vocab.build(["hello world .", "hello friend ."])
        self.assertIn("hello", vocab.token2idx)
        self.assertNotIn("world", vocab.token2idx)  # freq=1 filtered out

        tokens = tokenize("Hello unknown!")
        encoded = vocab.encode(tokens, add_sos=True, add_eos=True)
        self.assertEqual(encoded[0], 1)  # <sos>
        self.assertEqual(encoded[-1], 2)  # <eos>

    def test_forward_and_attention_weights_sum_to_one(self) -> None:
        src_vocab = Vocabulary("en", min_freq=1)
        tgt_vocab = Vocabulary("es", min_freq=1)
        src_vocab.build(["i love dogs .", "cats sleep well ."])
        tgt_vocab.build(["yo amo perros .", "gatos duermen bien ."])

        model = Seq2SeqAttention(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            embed_dim=16,
            hidden_dim=32,
            num_heads=4,
            dropout=0.0,
        )
        src = torch.tensor([[4, 5, 6, 2], [7, 8, PAD_IDX, PAD_IDX]], dtype=torch.long)
        tgt = torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2]], dtype=torch.long)

        logits, attn_hist = model(src, tgt, teacher_forcing_ratio=0.5)
        self.assertEqual(logits.shape, (2, 4, len(tgt_vocab)))
        self.assertEqual(attn_hist.shape, (2, 4, 4, 4))

        # Check softmax attention row sums = 1.0 and pad columns = 0.0 for item 1
        row_sums = attn_hist[1, 1:, :, :].sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4))
        self.assertTrue(torch.allclose(attn_hist[1, 1:, :, 2:], torch.zeros(3, 4, 2), atol=1e-5))

    def test_translate_returns_all_heads(self) -> None:
        src_vocab = Vocabulary("en", min_freq=1)
        tgt_vocab = Vocabulary("es", min_freq=1)
        src_vocab.build(["i love books ."])
        tgt_vocab.build(["yo amo libros ."])

        model = Seq2SeqAttention(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            embed_dim=16,
            hidden_dim=32,
            num_heads=4,
            dropout=0.0,
        )
        out = model.translate("i love books .", src_vocab, tgt_vocab, max_len=6)
        self.assertEqual(out["num_heads"], 4)
        self.assertIn("mean", out["attention_heads"])
        for h in range(1, 5):
            key = f"head_{h}"
            self.assertIn(key, out["attention_heads"])
            self.assertEqual(len(out["attention_heads"][key]), len(out["target_tokens"]))
            self.assertEqual(len(out["attention_heads"][key][0]), len(out["source_tokens"]))


class TestNMTFlaskAPI(unittest.TestCase):
    """Integration tests against the Flask API and saved trained checkpoint."""

    def setUp(self) -> None:
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_index_health_and_examples(self) -> None:
        idx_resp = self.client.get("/")
        self.assertEqual(idx_resp.status_code, 200)
        self.assertIn(b"Attention Visualizer", idx_resp.data)
        idx_resp.close()

        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        health = health_resp.get_json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["num_heads"], 4)
        self.assertGreaterEqual(health["metrics"]["corpus_pairs"], 10000)

        ex_resp = self.client.get("/api/examples")
        self.assertEqual(ex_resp.status_code, 200)
        self.assertGreaterEqual(len(ex_resp.get_json()["examples"]), 4)

    def test_translate_endpoint_valid_and_invalid(self) -> None:
        ok_resp = self.client.post(
            "/api/translate",
            json={"sentence": "where is my book ?"},
        )
        self.assertEqual(ok_resp.status_code, 200)
        data = ok_resp.get_json()
        self.assertTrue(len(data["translation"]) > 0)
        self.assertEqual(len(data["attention_heads"]["head_1"]), len(data["target_tokens"]))

        bad_resp = self.client.post("/api/translate", json={"sentence": "   "})
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
