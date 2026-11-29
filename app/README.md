# Live demo app

Streamlit app for the locked swap-aware LightGBM model: upload a photo and a caption, get a mismatch
(out-of-context) score with the step 11 operating thresholds (0.73 flag at ~5% false alarms, 0.65 review at ~10%).

- Public URL: https://ooc-misinfo-detector.streamlit.app
- Entrypoint: `app/streamlit_app.py`; dependencies: `app/requirements.txt` (CPU PyTorch).
- Run locally: `pip install -r app/requirements.txt && streamlit run app/streamlit_app.py`

Files:
- `ooc_model.py`: the scoring pipeline. It reproduces the step 9 features exactly: on the 7,264 full test pairs
  its swap features match `step9_swap_features.npz` to 6e-8 and its scores match the recorded curated test
  scores to 7e-6 (test ROC-AUC 0.8197 on the full test split).
- `assets/bank_{0,1}.npz`: the two reference banks (training-split CLIP embeddings at the rows saved in
  `outputs/models/swap_feature_banks.npz`, float16, about 44 MB each).
- `assets/lab.{json,npz}`: the caption-swap examples (photos from the NewsCLIPpings test split with their real and
  reused captions, stored CLIP embeddings). The VisualNews photos are not redistributed.
- `assets/test_scores.npz`: the final model's scores on the 7,264 full test pairs, for the flag-line explorer.
- `../.streamlit/config.toml`: light theme in the poster's colours.

CLIP ViT-B/32 weights (`openai/clip-vit-base-patch32`) download from Hugging Face on first start.
