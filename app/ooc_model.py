"""Scoring pipeline for the demo app: one (image, caption) pair -> P(out of context) from the locked
swap-aware LightGBM (step 11). Mirrors src/common.py pair_features and src/09_nonlinear_and_swaps.py
swap_features exactly; the reference banks are the training-split embeddings at the rows saved in
outputs/models/swap_feature_banks.npz (exported to app/assets/bank_{0,1}.npz, float16)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "outputs" / "models"
ASSETS = Path(__file__).resolve().parent / "assets"
CLIP_NAME = "openai/clip-vit-base-patch32"
K = 10
THR_REVIEW = 0.6503297375494236   # validation genuine pairs: 10% false alarms
THR_FLAG = 0.7319079472449423     # validation genuine pairs: 5% false alarms


def _l2(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def pair_features(I, T):
    return np.hstack([I, T, I * T, np.abs(I - T), (I * T).sum(1, keepdims=True)]).astype(np.float32)


def _topk_mean(S, k):
    part = np.partition(S, S.shape[1] - k, axis=1)[:, -k:]
    return part.mean(1), part.max(1)


def hub_features(QI, QT, BI, BT, k=K):
    cos = (QI * QT).sum(1)
    res = {}
    for name, Q, B in [("ic", QI, BT), ("ti", QT, BI), ("ii", QI, BI), ("tt", QT, BT)]:
        S = Q @ B.T
        dup = S > 0.9999
        S[dup] = -2.0
        hub, top1 = _topk_mean(S, k)
        res[name] = (hub, top1, S, dup)
    img_hub, img_top1, S_ic, d_ic = res["ic"]
    txt_hub, txt_top1, S_ti, d_ti = res["ti"]
    img_rank = ((S_ic >= cos[:, None]).sum(1)) / np.maximum((~d_ic).sum(1), 1)
    txt_rank = ((S_ti >= cos[:, None]).sum(1)) / np.maximum((~d_ti).sum(1), 1)
    return np.stack([2 * cos - img_hub - txt_hub, img_hub, txt_hub, img_top1, txt_top1,
                     img_rank, txt_rank, res["ii"][1], res["tt"][1], res["ii"][0], res["tt"][0]], 1).astype(np.float32)


class Adapter:
    """numpy port of the step 9 contrastive adapter heads: normalize(x + W2 relu(W1 x + b1) + b2)."""

    def __init__(self, sd):
        g = lambda k: sd[k].detach().cpu().numpy().astype(np.float32)
        self.p = {m: (g(f"{m}.f.0.weight"), g(f"{m}.f.0.bias"), g(f"{m}.f.3.weight"), g(f"{m}.f.3.bias"))
                  for m in ("img", "txt")}

    def __call__(self, X, which):
        W1, b1, W2, b2 = self.p[which]
        h = np.maximum(X @ W1.T + b1, 0.0)
        return _l2(X + h @ W2.T + b2)


class SwapScorer:
    """Everything except CLIP: banks, adapters, LightGBM. Works on L2-normalised 512-d embeddings."""

    def __init__(self):
        import lightgbm as lgb
        import torch
        ck = torch.load(MODELS / "swap_adapters.pt", map_location="cpu", weights_only=False)
        self.adapters = [Adapter(sd) for sd in ck["adapters"]]
        self.banks = []
        for h in (0, 1):
            b = np.load(ASSETS / f"bank_{h}.npz")
            BI, BT = _l2(b["img"]), _l2(b["txt"])
            a = self.adapters[h]
            self.banks.append({"BI": BI, "BT": BT, "aBI": a(BI, "img"), "aBT": a(BT, "txt")})
        self.booster = lgb.Booster(model_file=str(MODELS / "lgbm_swapaware.txt"))

    def swap_features(self, I, T):
        out = []
        for bank, a in zip(self.banks, self.adapters):
            h = hub_features(I, T, bank["BI"], bank["BT"])
            aI, aT = a(I, "img"), a(T, "txt")
            ah = hub_features(aI, aT, bank["aBI"], bank["aBT"])
            out.append(np.hstack([h, np.stack([(aI * aT).sum(1), ah[:, 0], ah[:, 5], ah[:, 6]], 1)]))
        return (0.5 * (out[0] + out[1])).astype(np.float32)

    def features(self, I, T):
        I, T = _l2(np.atleast_2d(I)), _l2(np.atleast_2d(T))
        return np.hstack([pair_features(I, T), self.swap_features(I, T)])

    def score(self, I, T):
        """P(out of context) for each pair, plus the raw cosine similarity."""
        X = self.features(I, T)
        return self.booster.predict(X), X[:, 2048]


class ClipEncoder:
    """CLIP ViT-B/32 via Hugging Face, the setup that reproduced the provided embeddings in steps 4 and 6
    (mean cosine 0.994 to the NewsCLIPpings image embeddings)."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(CLIP_NAME).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    def image(self, pil):
        with self.torch.no_grad():
            return self._image(pil)

    def text(self, caption):
        with self.torch.no_grad():
            return self._text(caption)

    def _image(self, pil):
        px = self.proc(images=pil, return_tensors="pt")["pixel_values"]
        out = self.model.vision_model(pixel_values=px)
        return _l2(self.model.visual_projection(out.pooler_output).detach().numpy())[0]

    def _text(self, caption):
        tok = self.proc.tokenizer([caption], padding=True, truncation=True, max_length=77, return_tensors="pt")
        out = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        n_tok = int(tok["attention_mask"].sum())
        return _l2(self.model.text_projection(out.pooler_output).detach().numpy())[0], n_tok

    def n_tokens(self, caption):
        return len(self.proc.tokenizer(caption)["input_ids"])


def verdict(p):
    if p >= THR_FLAG:
        return "flag", "Likely out of context"
    if p >= THR_REVIEW:
        return "review", "Flagged: possibly out of context, worth checking"
    return "ok", "No mismatch detected"
