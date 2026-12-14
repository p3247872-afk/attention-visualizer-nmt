# Attention Visualizer for Machine Translation (Seq2Seq + Multi-Head Attention)

An end-to-end **Neural Machine Translation (English → Spanish)** and **Interactive Attention Heatmap** web application built with **PyTorch**, **Flask**, and **Plotly.js**. All 12 project files are stored in a single flat directory for direct upload and cloud deployment.

## Requirement-to-Code Mapping

| Assignment Requirement | Implementation File & Location |
| :--- | :--- |
| **Train a recurrent seq2seq model with attention on >= 10,000 sentence pairs** | `parallel_corpus_en_es.tsv` (12,000 Tatoeba EN–ES pairs), `model.py` (`GRUEncoder`, `MultiHeadAttention`, `AttentionDecoder`, `Seq2SeqAttention`), `train_model.py` |
| **Web-based attention heatmap aligned with source & translated tokens** | `index.html` (`renderHeatmap` with Plotly.js heatmap, exact weight annotations, and `renderTokenInspector`) |
| **Controls to explore different attention heads** | `model.py` (`MultiHeadAttention` returns 4 per-head matrices) + `index.html` (head selector tabs `Mean`, `Head 1`–`Head 4`, and `Compare All 4 Heads` 2x2 grid) |
| **Public URL with lightweight API serving the trained model** | `app.py` (`/`, `/api/health`, `/api/examples`, `/api/translate`), `seq2seq_attention.pt`, `Procfile` (`gunicorn app:app`), `requirements.txt` |
| **Automated verification & pre-generated outputs** | `test_nmt.py` (5 `unittest` cases), `training_report.txt`, `attention_results.png` |

## Architecture & Design Decisions

1. **Recurrent BiGRU + 4-Head Scaled Attention**: Uses a 1-layer Bidirectional GRU encoder (`hidden_dim=128`, `embed_dim=96`) paired with a 4-head scaled attention decoder (`head_dim=32`). Masking `<pad>` indices with `-1e9` prior to `softmax` ensures every attention row sums strictly to `1.0` over valid source tokens.
2. **Honest 4-Head vs. 1-Head Ablation**: In `train_model.py` (8 epochs on 10,800 train / 1,200 validation pairs), the **4-head model** reached slightly higher validation token accuracy (`56.06%` vs `55.80%` for 1-head), whereas **1-head attention** achieved slightly higher smoothed BLEU (`19.57` vs `18.05`). On short 2–9 word sentences with `hidden_dim=128`, a single unified 128-dim attention head is slightly less fragmented for greedy decoding, while 4 heads provide richer multi-perspective alignment inspection in the visualizer.
3. **Flat-Directory Flask Setup**: `app.py` configures `template_folder` and `static_folder` to `BASE_DIR` so no `templates/` or `static/` folders are required.
4. **CPU-Friendly Serving**: `seq2seq_attention.pt` (~6.3 MB) loads lazily on CPU and runs inference in under 25ms per sentence with `workers=1` in `Procfile` to stay within free-tier cloud memory limits.

## Local Setup & Running

```bash
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                   # Starts immediately using saved seq2seq_attention.pt
```

Open `http://127.0.0.1:5000` in your browser.

## Re-Training & Running Tests

```bash
# Run all 5 unit & Flask integration tests
python -m unittest test_nmt.py -v

# Re-train on all 12,000 sentence pairs and regenerate report + plot
python train_model.py
```

## Cloud Deployment Steps (Render / Railway / Heroku)

1. Upload all 12 flat files to a public GitHub repository.
2. Create a new **Web Service** on Render or Railway connected to the repo.
3. **Build Command:**
   ```bash
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
4. **Start Command** (also in `Procfile`):
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4
   ```
5. Verify `/api/health` returns `{"status": "ok"}` and submit your live public URL.
