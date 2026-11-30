"""Realistic photo degradations at three severities (applied before resizing/normalisation).

blur      Gaussian blur, sigma 1.5 / 3 / 6 px (out of focus, camera shake)
lowres    downsample to 128 / 64 / 32 px on the long side, then back up (distant / cropped subject)
dark      exposure x0.5 / x0.3 / x0.15 (shade, dusk)
noise     additive Gaussian noise, std 0.05 / 0.10 / 0.20 of full range (low-light sensor noise)
jpeg      re-encode at quality 20 / 10 / 5 (messaging-app compression)
Noise is seeded per image so every model sees the identical corrupted photo.
"""

from __future__ import annotations

import cv2
import numpy as np

CORRUPTIONS = ("blur", "lowres", "dark", "noise", "jpeg")
LEVELS = {
    "blur": (1.5, 3.0, 6.0),
    "lowres": (128, 64, 32),
    "dark": (0.5, 0.3, 0.15),
    "noise": (0.05, 0.10, 0.20),
    "jpeg": (20, 10, 5),
}


def corrupt(rgb: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    if name == "none":
        return rgb
    level = LEVELS[name][severity - 1]
    if name == "blur":
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=level)
    if name == "lowres":
        h, w = rgb.shape[:2]
        scale = level / max(h, w)
        small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if name == "dark":
        return np.clip(rgb.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if name == "noise":
        rng = np.random.default_rng(seed)
        noisy = rgb.astype(np.float32) / 255.0 + rng.normal(0, level, rgb.shape)
        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    if name == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raise ValueError(name)
