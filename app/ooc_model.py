"""Inference for the demo app: one photo + up to three captions -> P(out of context) from the locked
swap-aware LightGBM (step 11).

Mirrors codes/common.py pair_features and codes/09_nonlinear_and_swaps.py swap_features exactly; the reference
banks are the training-split embeddings at the rows saved in outputs/models/swap_feature_banks.npz
(exported to app/assets/bank_{0,1}.npz, float16). This module does not import streamlit.

Public API: THR_FLAG, THR_REVIEW, MAX_CAPTIONS, load_image, check_caption,
make_clip, StubClip, ClipEncoder, Detector, SwapScorer.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import threading
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "outputs" / "models"
ASSETS = Path(__file__).resolve().parent / "assets"
CLIP_NAME = "openai/clip-vit-base-patch32"
K = 10
THR_REVIEW = 0.6503297375494236   # validation genuine pairs: 10% false alarms
THR_FLAG = 0.7319079472449423     # validation genuine pairs: 5% false alarms
MAX_CAPTIONS = 3
MAX_TOKENS = 77                    # CLIP text context length
MAX_BYTES = 15 * 1024 * 1024       # upload size limit
MAX_PIXELS = 60_000_000            # decompression-bomb guard
MIN_SIDE = 16
# reference-bank sizes (training split; evidence ranks are shares of these, averaged over the two banks)
BANK_PHOTOS = 25_000               # photos compared against the caption (photo_rank)
BANK_CAPTIONS = 17_768             # captions compared against the photo (caption_rank); banks hold 17,865 / 17,671

# order of the 15 swap-aware features (averaged over the two banks)
SWAP_NAMES = ["csls", "img_hub", "txt_hub", "img_top1", "txt_top1", "img_rank", "txt_rank",
              "ii_top1", "tt_top1", "ii_hub", "tt_hub", "a_cos", "a_csls", "a_img_rank", "a_txt_rank"]
_IDX = {n: i for i, n in enumerate(SWAP_NAMES)}


# ----------------------------------------------------------------------------------------------- inputs
def load_image(data: bytes):
    """Any PIL-readable upload -> (upright RGB PIL image, None) or (None, friendly one-sentence error)."""
    from PIL import Image, ImageOps

    if not data:
        return None, "The file is empty; please choose a photo."
    if len(data) > MAX_BYTES:
        return None, f"That file is {len(data) / 2**20:.0f} MB; please use a photo under 15 MB."
    old = Image.MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            Image.MAX_IMAGE_PIXELS = MAX_PIXELS
            im = Image.open(io.BytesIO(data))
            w, h = im.size
            if w * h > MAX_PIXELS:
                raise Image.DecompressionBombError("too many pixels")
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            im.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return None, "That image is too large (over 60 megapixels); please resize it and try again."
    except Exception:
        return None, ("Could not read that file as an image; if it is an iPhone HEIC photo, "
                      "export it as JPEG first.")
    finally:
        Image.MAX_IMAGE_PIXELS = old
    try:
        im = ImageOps.exif_transpose(im) or im
    except Exception:
        pass
    try:
        im = _to_rgb(im)
    except Exception:
        return None, "Could not convert that image to colour; please export it as JPEG or PNG and try again."
    if min(im.size) < MIN_SIDE:
        return None, f"That image is only {im.size[0]}x{im.size[1]} pixels; please use a photo at least 16 px on each side."
    return im, None


def _to_rgb(im):
    from PIL import Image

    mode = im.mode
    if mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif mode == "PA":
        im = im.convert("RGBA")
    elif mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
        a = np.asarray(im, dtype=np.float64)
        hi = 65535.0 if mode.startswith("I;16") else max(float(a.max()), 1.0)
        im = Image.fromarray(np.clip(a / hi * 255.0, 0, 255).astype(np.uint8), "L")
    elif mode == "F":
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        im = Image.fromarray(((a - lo) / max(hi - lo, 1e-12) * 255).astype(np.uint8), "L")
    elif mode == "L" and "transparency" in im.info:
        im = im.convert("LA")
    elif mode == "RGB" and "transparency" in im.info:
        im = im.convert("RGBA")
    if im.mode in ("RGBA", "LA", "RGBa", "La"):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB") if im.mode != "RGB" else im.copy()


_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def check_caption(text, n_tokens=None):
    """-> (cleaned caption or None, blocking error or None, list of non-blocking warnings).

    n_tokens: optional callable caption -> CLIP token count; without it, length is approximated by words."""
    clean = " ".join((text or "").split())
    if not clean:
        return None, "Please type a caption.", []
    letters = _LETTER.findall(clean)
    if not letters:
        return None, "The caption needs some words, not only numbers or symbols.", []
    warns = []
    words = clean.split()
    if len(words) < 4:
        warns.append("Very short captions give less reliable scores; news captions usually run a full sentence.")
    too_long = False
    if n_tokens is not None:
        try:
            too_long = int(n_tokens(clean)) > MAX_TOKENS
        except Exception:
            too_long = len(words) > 60
    else:
        too_long = len(words) > 60
    if too_long:
        warns.append("CLIP reads only the first 77 tokens (about 60 words); the rest of the caption is ignored.")
    non_ascii = sum(1 for c in letters if ord(c) > 127)
    if non_ascii / len(letters) > 0.5:
        warns.append("The model was trained on English news captions; other languages give unreliable scores.")
    return clean, None, warns


# ------------------------------------------------------------------------------- features (do not change)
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
        g = lambda k: sd[k].detach().cpu().numpy().astype(np.float32)  # noqa: E731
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
        self.n_bank = int(self.banks[0]["BT"].shape[0])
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

    def score_full(self, I, T):
        """-> (p (n,), cos (n,), swap features (n, 15)) computing the features once."""
        X = self.features(I, T)
        return self.booster.predict(X), X[:, 2048], X[:, 2049:]

    def score(self, I, T):
        """P(out of context) for each pair, plus the raw cosine similarity."""
        p, cos, _ = self.score_full(I, T)
        return p, cos


# ------------------------------------------------------------------------------------------------ CLIP
class ClipEncoder:
    """CLIP ViT-B/32 via Hugging Face, the setup that reproduced the provided embeddings in steps 4 and 6
    (mean cosine 0.994 to the NewsCLIPpings image embeddings). Uses vision_model -> visual_projection and
    text_model -> text_projection on pooler_output explicitly (stable across transformers 4.x / 5.x).
    no_grad is applied inside each method because streamlit runs scripts in a worker thread."""

    def __init__(self, name=CLIP_NAME):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(name).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    def image(self, pil):
        with self.torch.no_grad():
            px = self.proc(images=pil, return_tensors="pt")["pixel_values"]
            out = self.model.vision_model(pixel_values=px)
            return _l2(self.model.visual_projection(out.pooler_output).detach().cpu().numpy())[0]

    def text(self, caption):
        with self.torch.no_grad():
            tok = self.proc.tokenizer([caption], padding=True, truncation=True, max_length=MAX_TOKENS,
                                      return_tensors="pt")
            out = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
            emb = _l2(self.model.text_projection(out.pooler_output).detach().cpu().numpy())[0]
        return emb, self.n_tokens(caption)

    def n_tokens(self, caption):
        """Untruncated token count incl. start/end tokens (> 77 means CLIP drops the tail)."""
        return len(self.proc.tokenizer(caption)["input_ids"])


class StubClip:
    """Deterministic stand-in for ClipEncoder (no downloads, no torch): embeddings seeded from a hash of the
    input, L2-normalised. When app/assets/bank_0.npz exists the vectors are drawn near the training-bank
    distribution and share a common direction whose weight depends on the caption, so stub scores spread over
    all three levels (useful for UI tests and screenshots); otherwise they are plain random unit vectors."""

    dim = 512
    _bank = None

    @staticmethod
    def _seed(key: bytes):
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")

    @classmethod
    def _get_bank(cls):
        if cls._bank is None:
            try:
                b = np.load(ASSETS / "bank_0.npz")
                BI, BT = _l2(b["img"]), _l2(b["txt"])
                cls._bank = (BI, BT, BI[12345 % len(BI)])
            except Exception:
                cls._bank = False
        return cls._bank

    def image(self, pil):
        seed = self._seed(b"img" + str(pil.size).encode() + pil.convert("RGB").tobytes())
        rng = np.random.default_rng(seed)
        bank = self._get_bank()
        if not bank:
            return _l2(rng.standard_normal(self.dim))
        BI, _, g = bank
        return _l2(0.6 * BI[seed % len(BI)] + 0.4 * g + 0.01 * rng.standard_normal(self.dim))

    def text(self, caption):
        seed = self._seed(b"txt" + caption.encode("utf-8"))
        rng = np.random.default_rng(seed)
        bank = self._get_bank()
        if not bank:
            return _l2(rng.standard_normal(self.dim)), self.n_tokens(caption)
        _, BT, g = bank
        a = 0.1 + 0.35 * rng.random()
        e = _l2((1 - a) * BT[seed % len(BT)] + a * g + 0.01 * rng.standard_normal(self.dim))
        return e, self.n_tokens(caption)

    def n_tokens(self, caption):
        return len(caption.split()) + 2


def make_clip():
    """ClipEncoder normally; StubClip when env var OOC_STUB_CLIP=1 (tests, screenshots, offline)."""
    if os.environ.get("OOC_STUB_CLIP", "").strip().lower() in ("1", "true", "yes"):
        return StubClip()
    return ClipEncoder()


# -------------------------------------------------------------------------------------------- Detector
def level(p):
    """'consistent' | 'flag' | 'strong_flag' for a probability p."""
    if p >= THR_FLAG:
        return "strong_flag"
    if p >= THR_REVIEW:
        return "flag"
    return "consistent"


def _image_key(img):
    h = hashlib.md5()
    h.update(f"{img.mode}{img.size}".encode())
    h.update(img.tobytes())
    return h.hexdigest()


class Detector:
    """CLIP + SwapScorer, loaded once (cache with st.cache_resource in the UI). Thread-safe inference."""

    CACHE_SIZE = 16

    def __init__(self, clip=None, scorer=None):
        self.clip = clip if clip is not None else make_clip()
        self.scorer = scorer if scorer is not None else SwapScorer()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()   # torch modules + LRU are shared between sessions
        self.cache_hits = 0

    def n_tokens(self, caption):
        return int(self.clip.n_tokens(caption))

    def embed_image(self, img):
        """(512,) L2-normalised image embedding, LRU-cached by a hash of the pixels."""
        key = _image_key(img)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return self._cache[key]
            emb = np.asarray(self.clip.image(img), dtype=np.float32).reshape(-1)
            self._cache[key] = emb
            while len(self._cache) > self.CACHE_SIZE:
                self._cache.popitem(last=False)
            return emb

    def analyze(self, img, captions):
        """One result dict per caption (same order).

        Keys: caption, p (P(out of context)), consistency (1 - p), level, cos (raw CLIP cosine),
        truncated (caption longer than 77 CLIP tokens), evidence (caption_rank, photo_rank, csls,
        adapter_cos) and elapsed_ms.
        """
        if isinstance(captions, str):
            captions = [captions]
        captions = list(captions)
        if not captions:
            return []
        t0 = time.perf_counter()
        I = self.embed_image(img)
        texts, ntok = [], []
        with self._lock:
            for c in captions:
                e, n = self.clip.text(c)
                texts.append(np.asarray(e, dtype=np.float32).reshape(-1))
                ntok.append(int(n))
        T = np.stack(texts)
        Iq = np.repeat(I[None, :], len(captions), 0)
        p, cos, sw = self.scorer.score_full(Iq, T)
        elapsed = (time.perf_counter() - t0) * 1000.0
        out = []
        for j, c in enumerate(captions):
            pj = float(p[j])
            out.append({
                "caption": c, "p": pj, "consistency": 1.0 - pj, "level": level(pj),
                "cos": float(cos[j]), "truncated": ntok[j] > MAX_TOKENS,
                "evidence": {
                    "caption_rank": float(sw[j, _IDX["img_rank"]]),
                    "photo_rank": float(sw[j, _IDX["txt_rank"]]),
                    "csls": float(sw[j, _IDX["csls"]]),
                    "adapter_cos": float(sw[j, _IDX["a_cos"]]),
                },
                "elapsed_ms": elapsed,
            })
        return out


def verdict(p):
    """Legacy helper kept for older callers."""
    if p >= THR_FLAG:
        return "flag", "Likely out of context"
    if p >= THR_REVIEW:
        return "review", "Flagged: possibly out of context, worth checking"
    return "ok", "No mismatch detected"
