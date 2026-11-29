"""Shared fixtures for the demo app tests.

Hugging Face is not reachable in CI/sandbox runs, so the stub CLIP encoder is forced (OOC_STUB_CLIP=1)
before anything imports app/ooc_model.py. The stub is deterministic and L2-normalised; it exercises the
full pipeline (banks, adapters, LightGBM) without downloading weights.
"""
import io
import os
import sys
from pathlib import Path

os.environ["OOC_STUB_CLIP"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
APP_FILE = APP_DIR / "streamlit_app.py"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def scene(size=(320, 240)):
    """A small synthetic outdoor scene: sky, ground, sun, a house."""
    w, h = size
    im = Image.new("RGB", size, (135, 190, 235))
    d = ImageDraw.Draw(im)
    d.rectangle([0, int(h * 0.65), w, h], fill=(70, 140, 60))
    d.ellipse([int(w * 0.75), int(h * 0.08), int(w * 0.9), int(h * 0.08) + int(w * 0.15)], fill=(250, 210, 60))
    d.rectangle([int(w * 0.2), int(h * 0.42), int(w * 0.45), int(h * 0.7)], fill=(170, 80, 60))
    d.polygon([(int(w * 0.17), int(h * 0.42)), (int(w * 0.325), int(h * 0.25)), (int(w * 0.48), int(h * 0.42))],
              fill=(90, 50, 40))
    return im


def encode(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


@pytest.fixture(scope="session")
def ooc():
    import ooc_model
    return ooc_model


@pytest.fixture(scope="session")
def detector(ooc):
    return ooc.Detector()


@pytest.fixture(scope="session")
def jpeg_bytes():
    return encode(scene(), "JPEG", quality=90)


@pytest.fixture(scope="session")
def rgb_image():
    return scene()


@pytest.fixture
def rng():
    return np.random.default_rng(0)
