"""Image preprocessing for Neo's vision tower, matching llama.cpp's mtmd for qwen3vl_merger.

smart_resize (factor 32, --image-min/max-tokens) + Pillow-compatible bicubic resize + normalize
(mean = std = 0.5) + planar RGB float32 [3][ny][nx]. The resize replicates img_tool::resize_pillow
(mtmd-image.cpp): separable, normalized filter coefficients in 22-bit fixed point, uint8 between
passes. Pillow's own C implementation is the same algorithm; both are compared against the oracle.
"""
import math

import numpy as np

PATCH = 16
MERGE = 2
ALIGN = PATCH * MERGE

# mtmd hparams.set_limit_image_tokens(8, 4096) for qwen2vl/qwen3vl-style projectors
MIN_TOKENS = 8
MAX_TOKENS = 4096
MIN_PIXELS = MIN_TOKENS * ALIGN * ALIGN
MAX_PIXELS = MAX_TOKENS * ALIGN * ALIGN


def smart_resize(width, height, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, factor=ALIGN):
    """mtmd_image_preprocessor_qwen3vl::smart_resize (round-half-even, as std::nearbyint)."""
    h, w = float(height), float(width)
    h_bar = int(np.rint(h / factor)) * factor
    w_bar = int(np.rint(w / factor)) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        h_bar = int(math.floor(h / beta / factor)) * factor
        w_bar = int(math.floor(w / beta / factor)) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = int(math.ceil(h * beta / factor)) * factor
        w_bar = int(math.ceil(w * beta / factor)) * factor
    return max(factor, w_bar), max(factor, h_bar)


def _bicubic(x):
    x = -x if x < 0.0 else x
    a = -0.5
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


def _coefficients(in_size, out_size):
    """(first input pixel, count, weights) per output pixel, fixed point with 22 fractional bits."""
    PREC = 22
    support = 2.0
    scale = float(in_size) / out_size
    filterscale = max(scale, 1.0)
    support *= filterscale
    ss = 1.0 / filterscale
    out = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        cnt = xmax - xmin
        w = [_bicubic((k + xmin - center + 0.5) * ss) for k in range(cnt)]
        tot = math.fsum(w)
        if cnt and tot != 0.0:
            w = [v / tot for v in w]
        q = np.array([int(v * (1 << PREC) + (-0.5 if v < 0 else 0.5)) for v in w], dtype=np.int64)
        out.append((xmin, q))
    return out, PREC


def _pass(src, coef, prec, axis):
    """one separable pass: src [h][w] uint8 -> uint8, dst size from coef"""
    n_out = len(coef)
    if axis == 0:  # resample width
        dst = np.empty((src.shape[0], n_out), dtype=np.uint8)
        half = 1 << (prec - 1)
        for xx, (xmin, q) in enumerate(coef):
            acc = np.full(src.shape[0], half, dtype=np.int64)
            for k in range(q.size):
                if q[k]:
                    acc += src[:, xmin + k].astype(np.int64) * q[k]
            dst[:, xx] = np.clip(acc >> prec, 0, 255).astype(np.uint8)
        return dst
    dst = np.empty((n_out, src.shape[1]), dtype=np.uint8)
    half = 1 << (prec - 1)
    for yy, (ymin, q) in enumerate(coef):
        acc = np.full(src.shape[1], half, dtype=np.int64)
        for k in range(q.size):
            if q[k]:
                acc += src[ymin + k, :].astype(np.int64) * q[k]
        dst[yy, :] = np.clip(acc >> prec, 0, 255).astype(np.uint8)
    return dst


def resize_bicubic(img, out_w, out_h):
    """img uint8 [h][w][3] -> uint8 [out_h][out_w][3], Pillow-compatible, one channel at a time."""
    if img.shape[1] == out_w and img.shape[0] == out_h:
        return img
    cw, prec = _coefficients(img.shape[1], out_w)
    ch, _ = _coefficients(img.shape[0], out_h)
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    for c in range(3):
        tmp = _pass(img[:, :, c], cw, prec, 0)
        out[:, :, c] = _pass(tmp, ch, prec, 1)
    return out


def resize(rgb, out_w, out_h):
    """Bicubic like img_tool::resize_pillow. PIL's C path is bit-identical to resize_bicubic (checked on a
    700x500 image: 0 of 1 081 344 pixels differ), so it is used when importable; the numpy one is the reference."""
    if rgb.shape[1] == out_w and rgb.shape[0] == out_h:
        return rgb
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.BICUBIC))
    except Exception:
        return resize_bicubic(rgb, out_w, out_h)


def preprocess(rgb, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """rgb: uint8 [h][w][3] -> (planar float32 [3][ny][nx], nx, ny)."""
    h, w = rgb.shape[0], rgb.shape[1]
    nx, ny = smart_resize(w, h, min_pixels, max_pixels)
    img = resize(np.ascontiguousarray(rgb, dtype=np.uint8), nx, ny)
    x = img.astype(np.float32) / np.float32(255.0)
    x = (x - np.float32(0.5)) / np.float32(0.5)
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1))), nx, ny
