"""Pluggable visual embeddings and perceptual hashes.

The default SpectralSpatialBackend needs nothing but NumPy and is deterministic across
machines, which makes clustering reproducible and testable. TorchVisionBackend and
OpenClipBackend load lazily, only when asked for, and fail with an install hint when
their packages are missing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .imageops import ByteArray, FloatArray, luma, resize, sobel, to_float


class BackendUnavailable(RuntimeError):
    """An optional embedding backend's dependencies are not installed."""


@runtime_checkable
class EmbeddingBackend(Protocol):
    name: str
    version: str
    dim: int

    def embed(self, images: Sequence[ByteArray]) -> FloatArray:
        """Return an (n, dim) float32 array of L2-normalised embeddings."""
        ...


def l2_normalize(x: NDArray[Any], axis: int = -1) -> FloatArray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    out: FloatArray = (x / np.maximum(norm, 1e-12)).astype(np.float32)
    return out


# --------------------------------------------------------------------------- hashes


@lru_cache(maxsize=4)
def _dct_matrix(n: int) -> NDArray[np.float64]:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] /= np.sqrt(2.0)
    out: NDArray[np.float64] = m.astype(np.float64)
    return out


def _gray_small(image: ByteArray | FloatArray, size: tuple[int, int]) -> NDArray[np.float64]:
    g = luma(to_float(image))
    return np.asarray(Image.fromarray(g).resize(size, Image.Resampling.BOX), dtype=np.float64)


def _bits_to_int(bits: NDArray[np.bool_]) -> int:
    out = 0
    for b in bits.ravel():
        out = (out << 1) | int(b)
    return out


def phash(image: ByteArray | FloatArray) -> int:
    """64-bit DCT perceptual hash (low 8x8 frequencies vs their median)."""
    g = _gray_small(image, (32, 32))
    d = _dct_matrix(32)
    coeffs = (d @ g @ d.T)[:8, :8]
    med = np.median(coeffs.ravel()[1:])
    return _bits_to_int(coeffs > med)


def dhash(image: ByteArray | FloatArray) -> int:
    """64-bit gradient hash: is each pixel brighter than its right neighbour (9x8 grid)."""
    g = _gray_small(image, (9, 8))
    return _bits_to_int(g[:, 1:] > g[:, :-1])


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def hash_to_signs(h: int, bits: int = 64) -> FloatArray:
    out: FloatArray = np.array(
        [1.0 if (h >> (bits - 1 - i)) & 1 else -1.0 for i in range(bits)], dtype=np.float32
    )
    return out


# --------------------------------------------------------------------------- default backend


class SpectralSpatialBackend:
    """Deterministic multi-cue descriptor: colour layout, gradients, spectrum, pHash.

    Blocks are centred and L2-normalised separately before weighting, so no single cue
    dominates by scale. About a millisecond per image on one core.
    """

    name = "spectral"
    version = "s1"
    dim = 48 + 48 + 12 + 64
    _weights: ClassVar[dict[str, float]] = {"color": 1.0, "grad": 0.9, "fft": 0.5, "phash": 0.6}

    def embed(self, images: Sequence[ByteArray]) -> FloatArray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._one(im) for im in images])

    def _one(self, image: ByteArray) -> FloatArray:
        rgb = to_float(image)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=-1)
        small = resize(rgb[..., :3], (64, 64))
        r, g, b = small[..., 0], small[..., 1], small[..., 2]
        # Opponent colour layout made exposure-tolerant: chroma is divided by mean
        # brightness and the brightness layout is z-scored, so a bracketed or slightly
        # blown frame still looks like its burst mates.
        bright = (r + g + b) / 3.0
        level = max(float(bright.mean()), 0.05)
        o1 = (r - g) / level
        o2 = (r + g - 2 * b) / (2.0 * level)
        o3 = (bright - bright.mean()) / max(float(bright.std()), 0.02) * 0.25
        opp = np.stack([o1, o2, o3], axis=-1)
        color = opp.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).ravel()

        gray = luma(small)
        grad = [self._orient_hist(gray, cells=2), self._orient_hist(resize(gray, (32, 32)), 1)]
        grad_v = np.concatenate(grad)

        win = np.outer(np.hanning(64), np.hanning(64))
        power = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))) ** 2
        yy, xx = np.mgrid[-32:32, -32:32]
        rad = np.hypot(yy, xx)
        ang = np.mod(np.arctan2(yy, xx), np.pi)
        fft_v = []
        for lo, hi in ((2, 6), (6, 14), (14, 30)):
            for o in range(4):
                a0 = o * np.pi / 4
                sel = (rad >= lo) & (rad < hi) & (np.mod(ang - a0 + np.pi / 8, np.pi) < np.pi / 4)
                fft_v.append(np.log1p(power[sel].sum()))
        fft = np.asarray(fft_v)

        blocks = {
            "color": color,
            "grad": grad_v - grad_v.mean(),
            "fft": fft - fft.mean(),
            "phash": hash_to_signs(phash(image)),
        }
        parts = [self._weights[k] * l2_normalize(v.astype(np.float32)) for k, v in blocks.items()]
        return l2_normalize(np.concatenate(parts))

    @staticmethod
    def _orient_hist(gray: FloatArray, cells: int) -> NDArray[np.float64]:
        gx, gy = sobel(gray)
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi)
        bins = np.minimum((ang / np.pi * 8).astype(np.int64), 7)
        h, w = gray.shape
        out = []
        for cy in range(cells):
            for cx in range(cells):
                sl = (
                    slice(cy * h // cells, (cy + 1) * h // cells),
                    slice(cx * w // cells, (cx + 1) * w // cells),
                )
                hist = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=8)
                out.append(hist / max(hist.sum(), 1e-9))
        if cells > 1:
            total = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=8)
            out.append(total / max(total.sum(), 1e-9))
        return np.concatenate(out)


# --------------------------------------------------------------------------- torch backends


def _auto_device(torch: Any, device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _require(module: str, extra: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:
        raise BackendUnavailable(
            f"{module} is not installed; install with: pip install 'framecull[{extra}]'"
        ) from exc


class TorchVisionBackend:
    """ImageNet backbone features (classifier removed), batched, CUDA > MPS > CPU."""

    MODELS = ("resnet18", "resnet50", "mobilenet_v3_small", "mobilenet_v3_large", "convnext_tiny")

    def __init__(self, model: str = "resnet18", device: str = "auto", batch_size: int = 32) -> None:
        torch = _require("torch", "torch")
        tv = _require("torchvision", "torch")
        if model not in self.MODELS:
            raise ValueError(f"unsupported model {model!r}; choose from {self.MODELS}")
        self._torch = torch
        weights = tv.models.get_model_weights(model).DEFAULT
        net = tv.models.get_model(model, weights=weights)
        if hasattr(net, "fc"):
            net.fc = torch.nn.Identity()
        elif model.startswith("convnext"):
            net.classifier[-1] = torch.nn.Identity()
        else:
            net.classifier = torch.nn.Identity()
        self.device = _auto_device(torch, device)
        self._net = net.eval().to(self.device)
        self._transform = weights.transforms()
        self.batch_size = batch_size
        self.name = f"torch:{model}"
        self.version = f"tv1:{weights}"
        with torch.no_grad():
            self.dim = int(self._forward([np.zeros((64, 64, 3), dtype=np.uint8)]).shape[1])

    def _forward(self, images: Sequence[ByteArray]) -> FloatArray:
        torch = self._torch
        batch = torch.stack(
            [
                self._transform(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1))
                for im in images
            ]
        ).to(self.device)
        feats = self._net(batch).float().cpu().numpy()
        return l2_normalize(feats.reshape(len(images), -1))

    def embed(self, images: Sequence[ByteArray]) -> FloatArray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with self._torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                out.append(self._forward(images[i : i + self.batch_size]))
        return np.concatenate(out)


DEFAULT_POSITIVE = (
    "a sharp, well exposed, beautifully composed photograph",
    "a professional photo with the subject in crisp focus",
)
DEFAULT_NEGATIVE = (
    "a blurry, out of focus photo",
    "a badly exposed, washed out or too dark photo",
)


class OpenClipBackend:
    """CLIP image embeddings plus zero-shot aesthetic prompt scoring."""

    def __init__(
        self,
        model: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        torch = _require("torch", "clip")
        open_clip = _require("open_clip", "clip")
        self._torch = torch
        self.device = _auto_device(torch, device)
        net, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self._net = net.eval().to(self.device)
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(model)
        self.batch_size = batch_size
        self.name = f"clip:{model}"
        self.version = f"oc1:{pretrained}"
        self.dim = int(self.embed([np.zeros((64, 64, 3), dtype=np.uint8)]).shape[1])

    def embed(self, images: Sequence[ByteArray]) -> FloatArray:
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                chunk = images[i : i + self.batch_size]
                batch = torch.stack([self._preprocess(Image.fromarray(im)) for im in chunk])
                feats = self._net.encode_image(batch.to(self.device)).float().cpu().numpy()
                out.append(l2_normalize(feats))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)

    def encode_text(self, prompts: Sequence[str]) -> FloatArray:
        torch = self._torch
        with torch.no_grad():
            tokens = self._tokenizer(list(prompts)).to(self.device)
            return l2_normalize(self._net.encode_text(tokens).float().cpu().numpy())

    def score_prompts(
        self,
        embeddings: FloatArray,
        positive: Sequence[str] = DEFAULT_POSITIVE,
        negative: Sequence[str] = DEFAULT_NEGATIVE,
        temperature: float = 100.0,
    ) -> FloatArray:
        """P(positive) for each image embedding, from a softmax over prompt similarities."""
        return prompt_probability(
            embeddings, self.encode_text(positive), self.encode_text(negative), temperature
        )


def prompt_probability(
    image_emb: FloatArray, pos_emb: FloatArray, neg_emb: FloatArray, temperature: float = 100.0
) -> FloatArray:
    """Two-way softmax between the mean positive and mean negative prompt similarity."""
    pos = (image_emb @ pos_emb.T).mean(axis=1)
    neg = (image_emb @ neg_emb.T).mean(axis=1)
    z = np.clip(temperature * (pos - neg), -60, 60)
    out: FloatArray = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return out


# --------------------------------------------------------------------------- registry

_REGISTRY: dict[str, Callable[..., EmbeddingBackend]] = {
    "spectral": SpectralSpatialBackend,
    "torchvision": TorchVisionBackend,
    "clip": OpenClipBackend,
}


def get_backend(name: str = "spectral", **kwargs: Any) -> EmbeddingBackend:
    """Instantiate a backend by name: spectral, torchvision[:model] or clip[:model]."""
    base, _, variant = name.partition(":")
    if base not in _REGISTRY:
        raise ValueError(f"unknown embedding backend {name!r}; choose from {sorted(_REGISTRY)}")
    if variant:
        kwargs.setdefault("model", variant)
    return _REGISTRY[base](**kwargs)


def available_backends() -> dict[str, bool]:
    """Which backends can load in this environment (without loading weights)."""
    import importlib.util

    has = importlib.util.find_spec
    return {
        "spectral": True,
        "torchvision": has("torch") is not None and has("torchvision") is not None,
        "clip": has("torch") is not None and has("open_clip") is not None,
    }
