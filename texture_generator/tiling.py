"""
TileProcessor — Seamless Tileability Processing
================================================
Makes textures seamlessly tileable using cross-fade blending at borders.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from loguru import logger


class TileProcessor:
    """Makes textures seamlessly tileable via edge blending."""

    def __init__(self, blend_width: int = 64):
        self.blend_width = blend_width

    def make_tileable(self, image: Image.Image) -> Image.Image:
        """Apply seamless tiling via mirrored cross-fade at edges."""
        arr = np.array(image).astype(np.float32)
        bw = min(self.blend_width, arr.shape[0] // 4, arr.shape[1] // 4)
        if bw < 2:
            return image

        result = arr.copy()
        # Horizontal seam blending
        result = self._blend_axis(result, bw, axis=1)
        # Vertical seam blending
        result = self._blend_axis(result, bw, axis=0)
        
        return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), image.mode)

    def _blend_axis(self, arr: np.ndarray, bw: int, axis: int) -> np.ndarray:
        """Blend edges along one axis for seamless wrap-around."""
        result = arr.copy()
        size = arr.shape[axis]
        alpha = np.linspace(0, 1, bw).astype(np.float32)

        for i in range(bw):
            a = alpha[i]
            if axis == 1:
                left = arr[:, i]
                right = arr[:, size - bw + i]
                blended = left * (1 - a) + right * a
                result[:, i] = blended
                result[:, size - bw + i] = left * a + right * (1 - a)
            else:
                top = arr[i, :]
                bottom = arr[size - bw + i, :]
                blended = top * (1 - a) + bottom * a
                result[i, :] = blended
                result[size - bw + i, :] = top * a + bottom * (1 - a)
        return result

    def verify_tileability(self, image: Image.Image, tolerance: float = 10.0) -> dict:
        """Check how well the texture tiles by comparing border pixels."""
        arr = np.array(image).astype(np.float32)
        h_diff = np.mean(np.abs(arr[:, 0] - arr[:, -1]))
        v_diff = np.mean(np.abs(arr[0, :] - arr[-1, :]))
        score = 1.0 - min((h_diff + v_diff) / 2.0 / 255.0, 1.0)
        return {
            "tileability_score": round(score, 4),
            "horizontal_seam_error": round(h_diff, 2),
            "vertical_seam_error": round(v_diff, 2),
            "is_tileable": score >= (1.0 - tolerance / 255.0),
        }
