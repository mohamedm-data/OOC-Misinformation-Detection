# Caption Check: live demo app

A try-it demo of the project's out-of-context detector. Upload your own photo (or take one with the phone
camera), type the caption that ran with it, and press Analyze. The app returns a mismatch score from 0 to 1
(the probability that the caption is out of context), a verdict, and a short plain-English explanation.
You can compare up to three captions for the same photo; they come back ranked, best match first.

- Public URL: https://ooc-misinfo-detector.streamlit.app
- Verdicts: score of 0.65 or more is flagged for checking (about 10% false alarms on real pairs);
  0.73 or more is a strong flag (about 5%). The score is a prompt for human checking, not a verdict.
- Model: frozen CLIP ViT-B/32, 2,049 pair features plus 15 swap-aware features against two training-split
  reference banks, then LightGBM. Test ROC-AUC 0.82 overall, 0.73 on the hardest (CLIP-matched) swaps.
- Trained on English news captions (NewsCLIPpings). CLIP reads at most 77 tokens of a caption.

## Run locally

```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

CLIP weights (`openai/clip-vit-base-patch32`, about 600 MB) download from Hugging Face on the first start and
are cached after that, so the first analysis takes about 30 seconds. Set `OOC_STUB_CLIP=1` to run with a
deterministic stand-in encoder (no download; the scores are then meaningless, useful only for UI work and tests).

## Files

- `streamlit_app.py`: the page (header, photo and caption input, Analyze, results, How it works, Limits, footer).
- `ui/style.py`: the CSS injected once. `ui/results.py`: verdict card, score bar, comparison and the
  "Why this score" panel.
- `ooc_model.py`: image and caption checks (`load_image`, `check_caption`), the CLIP encoder (and the stub),
  and `Detector`, which scores one photo against one to three captions. Its feature code reproduces the
  recorded test scores to within 1e-5.
- `assets/bank_{0,1}.npz`: the two reference banks (training-split CLIP embeddings, float16, about 44 MB each).
- `assets/test_scores.npz`: the final model's scores on the 7,264 full test pairs (used by the parity test).
- `../outputs/models/`: `lgbm_swapaware.txt` (LightGBM) and `swap_adapters.pt` (the two small adapters).
- `../.streamlit/config.toml`: dark theme and upload limit.
- `requirements.txt`: what Streamlit Community Cloud installs (CPU-only PyTorch).

## Tests

```
pip install pytest
python -m pytest app/tests -q
```

The suite uses the stub encoder, so it runs offline. It covers the image and caption checks (many formats,
corrupt, tiny and oversized files, empty, symbol-only, short, long and non-English captions), the `Detector`
result format, the rendered results, full end-to-end runs of the page with Streamlit's `AppTest`, a scan for
emoji, and a numerical parity check against the recorded test scores (skipped when the test embeddings
are not available).

`python app/tests/screenshot.py [out_dir]` starts the app with the stub encoder and saves desktop and phone
screenshots with Playwright (needs `pip install playwright` and a local Chrome).
