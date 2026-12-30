"""Pure-NumPy image primitives shared by the analysis modules.

Everything here works on float32 arrays in [0, 1] unless stated otherwise. Keeping the
primitives in one place lets quality, embeddings and synth agree on exactly the same
filters, and keeps the core free of OpenCV and SciPy.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray = NDArray[np.float32]
ByteArray = NDArray[np.uint8]

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def to_float(image: ByteArray | FloatArray) -> FloatArray:
    """Return a float32 copy in [0, 1]."""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / np.float32(255.0)
    return np.clip(image.astype(np.float32, copy=False), 0.0, 1.0)


def to_uint8(image: FloatArray) -> ByteArray:
    out: ByteArray = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    return out


def luma(rgb: FloatArray) -> FloatArray:
    """Rec. 709 luma of an (H, W, 3) image; 2-D input is returned as float32."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32, copy=False)
    out: FloatArray = (rgb[..., :3] @ LUMA_WEIGHTS).astype(np.float32)
    return out


def box_blur(img: FloatArray, radius: int) -> FloatArray:
    """Mean filter of size (2r+1)^2 via an integral image, reflect-padded. O(1) per pixel."""
    if radius <= 0:
        return img.astype(np.float32, copy=True)
    pad = [(radius + 1, radius), (radius + 1, radius)] + [(0, 0)] * (img.ndim - 2)
    padded = np.pad(img.astype(np.float64), pad, mode="reflect")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    k = 2 * radius + 1
    total = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    out: FloatArray = (total / float(k * k)).astype(np.float32)
    return out


def gaussian_blur(img: FloatArray, sigma: float) -> FloatArray:
    """Approximate Gaussian blur with three successive box blurs."""
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    radius = max(1, round(np.sqrt(12.0 * sigma * sigma / 3.0 + 1.0) / 2.0))
    out = img
    for _ in range(3):
        out = box_blur(out, radius)
    return out


def sobel(gray: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Sobel derivatives (gx, gy) of a 2-D image with edge padding."""
    p = np.pad(gray, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return gx.astype(np.float32) / 8.0, gy.astype(np.float32) / 8.0


def laplacian(gray: FloatArray) -> FloatArray:
    """4-neighbour Laplacian with edge padding."""
    p = np.pad(gray, 1, mode="edge")
    out = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    return out.astype(np.float32)


def noise_sigma(gray: FloatArray) -> float:
    """Immerkaer (1996) fast noise standard deviation estimate."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    p = gray.astype(np.float64)
    m = (
        p[:-2, :-2]
        - 2 * p[:-2, 1:-1]
        + p[:-2, 2:]
        - 2 * p[1:-1, :-2]
        + 4 * p[1:-1, 1:-1]
        - 2 * p[1:-1, 2:]
        + p[2:, :-2]
        - 2 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    return float(np.sqrt(np.pi / 2.0) * np.abs(m).sum() / (6.0 * (w - 2) * (h - 2)))


def resize(img: FloatArray, size: tuple[int, int]) -> FloatArray:
    """Resize a float image to (width, height) with Pillow's bilinear filter, per channel."""
    w, h = size
    if img.ndim == 2:
        out = Image.fromarray(img.astype(np.float32)).resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(out, dtype=np.float32)
    channels = [resize(img[..., c], size) for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def resize_uint8(img: ByteArray, size: tuple[int, int]) -> ByteArray:
    pil = Image.fromarray(img)
    return np.asarray(pil.resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def fit_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Scale (width, height) so the long side is at most max_side, keeping even-free rounding."""
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def disk_kernel(radius: float) -> FloatArray:
    """Normalised circular aperture, the point spread function of an out-of-focus lens."""
    r = max(radius, 0.5)
    n = int(np.ceil(r))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    k = np.clip(r + 0.5 - np.sqrt(x * x + y * y), 0.0, 1.0).astype(np.float32)
    out: FloatArray = (k / k.sum()).astype(np.float32)
    return out


def motion_kernel(length: float, angle_deg: float) -> FloatArray:
    """Linear motion-blur kernel of a given length (pixels) and direction."""
    n = max(1, int(np.ceil(length / 2.0)))
    size = 2 * n + 1
    k = np.zeros((size, size), dtype=np.float32)
    theta = np.deg2rad(angle_deg)
    for t in np.linspace(-length / 2.0, length / 2.0, max(2, int(length * 3))):
        x = n + t * np.cos(theta)
        y = n - t * np.sin(theta)
        xi, yi = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - xi, y - yi
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                if 0 <= yi + dy < size and 0 <= xi + dx < size:
                    k[yi + dy, xi + dx] += wx * wy
    out: FloatArray = (k / k.sum()).astype(np.float32)
    return out


def fft_convolve(img: FloatArray, kernel: FloatArray) -> FloatArray:
    """Convolve a 2-D or (H, W, C) image with a small kernel via FFT, reflect-padded."""
    if img.ndim == 3:
        return np.stack([fft_convolve(img[..., c], kernel) for c in range(img.shape[2])], -1)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    shape = padded.shape
    kpad = np.zeros(shape, dtype=np.float32)
    kpad[:kh, :kw] = kernel
    kpad = np.roll(kpad, (-ph, -pw), axis=(0, 1))
    out = np.fft.irfft2(np.fft.rfft2(padded) * np.fft.rfft2(kpad), s=shape)
    return out[ph : ph + img.shape[0], pw : pw + img.shape[1]].astype(np.float32)


def tile_view(img: FloatArray, grid: tuple[int, int]) -> FloatArray:
    """Crop to a multiple of the grid and return an (gh, gw, th, tw) view of tiles."""
    gh, gw = grid
    h, w = img.shape[:2]
    th, tw = h // gh, w // gw
    if th == 0 or tw == 0:
        raise ValueError(f"image {w}x{h} is too small for a {gw}x{gh} tile grid")
    cropped = img[: th * gh, : tw * gw]
    return cropped.reshape(gh, th, gw, tw).swapaxes(1, 2)


def tile_mean(img: FloatArray, grid: tuple[int, int]) -> FloatArray:
    gh, gw = grid
    h, w = img.shape[:2]
    th, tw = h // gh, w // gw
    if th == 0 or tw == 0:
        raise ValueError(f"image {w}x{h} is too small for a {gw}x{gh} tile grid")
    blocks = img[: th * gh, : tw * gw].reshape(gh, th, gw, tw)
    out: FloatArray = blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)
    return out


def grid_for(height: int, width: int, long_cells: int) -> tuple[int, int]:
    """Aspect-aware tile grid with long_cells cells along the long side."""
    if width >= height:
        return max(2, round(long_cells * height / width)), long_cells
    return long_cells, max(2, round(long_cells * width / height))


def rgb_to_ycbcr(rgb: FloatArray) -> FloatArray:
    """Full-range BT.601 YCbCr on the 0-255 scale (the classic skin-chroma space)."""
    r, g, b = rgb[..., 0] * 255.0, rgb[..., 1] * 255.0, rgb[..., 2] * 255.0
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    out: FloatArray = np.stack([y, cb, cr], axis=-1).astype(np.float32)
    return out


def label_components(mask: NDArray[np.bool_], max_iter: int = 512) -> NDArray[np.int64]:
    """4-connected component labels of a boolean mask (-1 for background).

    Vectorised min-label propagation with pointer jumping: every foreground pixel starts
    with its own flat index, repeatedly takes the minimum label of its 4-neighbours, and
    then jumps to its label's label. Converges in O(log diameter) jumps for typical
    blobs, without SciPy and without a Python loop over pixels.
    """
    h, w = mask.shape
    big = np.int64(h * w)
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    lab = np.where(mask, idx, big)
    for _ in range(max_iter):
        prev = lab
        m = lab.copy()
        m[1:, :] = np.minimum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.minimum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.minimum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.minimum(m[:, :-1], lab[:, 1:])
        m = np.where(mask, m, big)
        flat = m.ravel()
        fg = flat < big
        for _ in range(4):
            flat[fg] = np.minimum(flat[fg], flat[flat[fg]])
        lab = flat.reshape(h, w)
        if np.array_equal(lab, prev):
            break
    out: NDArray[np.int64] = np.where(mask, lab, -1)
    return out


def component_stats(labels: NDArray[np.int64]) -> list[tuple[int, int, int, int, int, int]]:
    """(label, area, x0, y0, x1, y1) for each component, largest first; x1/y1 exclusive."""
    fg = labels >= 0
    if not fg.any():
        return []
    ys, xs = np.nonzero(fg)
    lab = labels[fg]
    uniq, inv, area = np.unique(lab, return_inverse=True, return_counts=True)
    x0 = np.full(len(uniq), labels.shape[1], dtype=np.int64)
    y0 = np.full(len(uniq), labels.shape[0], dtype=np.int64)
    x1 = np.zeros(len(uniq), dtype=np.int64)
    y1 = np.zeros(len(uniq), dtype=np.int64)
    np.minimum.at(x0, inv, xs)
    np.minimum.at(y0, inv, ys)
    np.maximum.at(x1, inv, xs + 1)
    np.maximum.at(y1, inv, ys + 1)
    rows = [
        (int(uniq[i]), int(area[i]), int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i]))
        for i in range(len(uniq))
    ]
    return sorted(rows, key=lambda r: -r[1])
