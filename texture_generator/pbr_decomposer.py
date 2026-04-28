"""
PBRDecomposer — PBR Map Decomposition from Albedo
==================================================
Extracts roughness, metallic, and normal maps from a single albedo texture
using gradient analysis, luminance heuristics, and Sobel-based normals.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional
import numpy as np
from PIL import Image, ImageFilter
from loguru import logger


class PBRDecomposer:
    """Decomposes albedo into PBR channels via image-analysis heuristics."""

    def __init__(self, normal_strength: float = 1.0, roughness_bias: float = 0.5,
                 metallic_threshold: float = 0.7):
        self.normal_strength = normal_strength
        self.roughness_bias = roughness_bias
        self.metallic_threshold = metallic_threshold

    def decompose(self, albedo: Image.Image, save_dir: Optional[Path] = None) -> Dict[str, Image.Image]:
        """Decompose albedo into full PBR map set."""
        logger.info(f"Decomposing albedo ({albedo.size}) into PBR channels")
        arr = np.array(albedo.convert("RGB")).astype(np.float32) / 255.0
        results = {
            "albedo": albedo,
            "roughness": self.estimate_roughness(arr),
            "metallic": self.estimate_metallic(arr),
            "normal": self.estimate_normal(arr),
        }
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            for name, img in results.items():
                path = save_dir / f"decomposed_{name}.png"
                img.save(path)
                logger.info(f"Saved decomposed {name} → {path}")
        return results

    def estimate_roughness(self, arr: np.ndarray) -> Image.Image:
        """Roughness from high-frequency gradient magnitude."""
        gray = np.mean(arr, axis=2)
        gy, gx = np.gradient(gray)
        mag = np.sqrt(gx**2 + gy**2)
        if mag.max() > 0:
            mag /= mag.max()
        roughness = np.clip(mag * 2.0 + self.roughness_bias - 0.3, 0.0, 1.0)
        img = Image.fromarray((roughness * 255).astype(np.uint8), "L")
        return img.filter(ImageFilter.GaussianBlur(radius=2))

    def estimate_metallic(self, arr: np.ndarray) -> Image.Image:
        """Metallic from luminance + low saturation detection."""
        lum = 0.2126 * arr[:,:,0] + 0.7152 * arr[:,:,1] + 0.0722 * arr[:,:,2]
        sat = arr.max(axis=2) - arr.min(axis=2)
        metallic = np.where((lum > self.metallic_threshold) & (sat < 0.2), lum, 0.0)
        return Image.fromarray((np.clip(metallic, 0, 1) * 255).astype(np.uint8), "L")

    def estimate_normal(self, arr: np.ndarray) -> Image.Image:
        """Tangent-space normal map via Sobel gradients."""
        gray = np.mean(arr, axis=2)
        gy, gx = np.gradient(gray)
        gx *= self.normal_strength
        gy *= self.normal_strength
        mag = np.sqrt(gx**2 + gy**2 + 1.0)
        normal = np.zeros((*gray.shape, 3), dtype=np.float32)
        normal[:,:,0] = (gx / mag) * 0.5 + 0.5
        normal[:,:,1] = (gy / mag) * 0.5 + 0.5
        normal[:,:,2] = (1.0 / mag) * 0.5 + 0.5
        return Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB")

    def estimate_height(self, arr: np.ndarray) -> Image.Image:
        """Height map from luminance (darker=lower, brighter=higher)."""
        lum = np.clip(np.mean(arr, axis=2), 0, 1)
        return Image.fromarray((lum * 255).astype(np.uint8), "L")
