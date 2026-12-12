"""Testbildegenerator og innlasting av bildebibliotek fra assets/bilder/."""

import math
import os
from typing import List, Tuple
import numpy as np
from PIL import Image


def generate_synthetic_test_image(width: int = 256, height: int = 256) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.float64)
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]

    img[:, :, 0] = 120 + 95 * np.sin(2.5 * math.pi * x) * np.cos(1.5 * math.pi * y)
    img[:, :, 1] = 125 + 95 * np.cos(2.0 * math.pi * y) * (1 - 0.4 * x)
    img[:, :, 2] = 130 + 100 * np.sin(2.0 * math.pi * (x + y))

    h2, w2 = height // 2, width // 2
    yy, xx = np.mgrid[0:h2, 0:w2]
    wave = 45 * np.sin(xx * 0.45) * np.cos(yy * 0.45)
    img[h2:, w2:, 0] = np.clip(140 + wave + 40 * (xx / w2), 0, 255)
    img[h2:, w2:, 1] = np.clip(120 - wave * 0.8 + 50 * (yy / h2), 0, 255)
    img[h2:, w2:, 2] = np.clip(110 + wave * 0.5, 0, 255)

    patches = [
        (200, 50, 50),   (50, 175, 70),   (55, 95, 200),   (225, 205, 45),
        (195, 75, 165),  (45, 185, 195),  (220, 125, 45),  (95, 65, 175),
        (180, 145, 120), (80, 130, 60),   (235, 235, 235), (45, 45, 45),
    ]
    pw = max(12, (width // 2 - 20) // 4)
    ph = max(12, (height // 2 - 20) // 3)
    for idx, col in enumerate(patches):
        r, c = idx // 4, idx % 4
        y0, x0 = 10 + r * (ph + 4), 10 + c * (pw + 4)
        img[y0:y0 + ph, x0:x0 + pw] = col

    cy, cx = int(height * 0.75), int(width * 0.25)
    rad = min(height, width) // 6
    Y_g, X_g = np.ogrid[:height, :width]
    dist = (Y_g - cy) ** 2 + (X_g - cx) ** 2
    img[dist <= rad ** 2] = (70, 165, 85)
    img[dist <= (rad * 0.62) ** 2] = (205, 75, 65)
    img[dist <= (rad * 0.30) ** 2] = (65, 110, 220)

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def list_asset_images(assets_dir: str) -> List[Tuple[str, str]]:
    if not os.path.isdir(assets_dir):
        return []
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")
    return [
        (fn, os.path.join(assets_dir, fn))
        for fn in sorted(os.listdir(assets_dir))
        if fn.lower().endswith(exts)
    ]
