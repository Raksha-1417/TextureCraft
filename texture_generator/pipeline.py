"""
TexturePipeline — End-to-End Texture Generation Orchestrator
=============================================================
Orchestrates prompt → generation → PBR decomposition → tiling → output.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, List
from PIL import Image
from loguru import logger
import json, time

from texture_generator.generator import TextureEngine
from texture_generator.pbr_decomposer import PBRDecomposer
from texture_generator.tiling import TileProcessor
from texture_generator.material_presets import MaterialPresets, MaterialPreset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TextureGenConfig, TEXTURE_DIR


class TexturePipeline:
    """
    End-to-end orchestrator: prompt → PBR textures → tileable output.

    Supports two generation strategies:
    1. Direct per-channel generation (higher quality, more GPU time)
    2. Albedo-only + PBR decomposition (faster, CPU fallback)
    """

    def __init__(self, config: Optional[TextureGenConfig] = None,
                 strategy: str = "direct"):
        self.config = config or TextureGenConfig()
        self.strategy = strategy  # "direct" or "decompose"
        self.engine = TextureEngine(self.config)
        self.decomposer = PBRDecomposer()
        self.tiler = TileProcessor(blend_width=self.config.tile_blend_width)
        logger.info(f"TexturePipeline initialized — strategy={strategy}")

    def run(self, prompt: str, preset_name: Optional[str] = None,
            seed: Optional[int] = None, output_dir: Optional[Path] = None,
            enable_tiling: Optional[bool] = None) -> Dict:
        """
        Execute the full texture generation pipeline.

        Returns dict with 'textures', 'metadata', and 'tiling_report'.
        """
        t0 = time.time()
        output_dir = Path(output_dir or self.config.output_dir)
        enable_tiling = enable_tiling if enable_tiling is not None else self.config.enable_tiling

        # Apply preset if specified
        preset = None
        if preset_name:
            preset = MaterialPresets.get(preset_name)
            prompt = f"{prompt}, {preset.prompt_base}"
            logger.info(f"Using preset '{preset.name}' — enhanced prompt")

        # Generate textures
        if self.strategy == "direct":
            textures = self._generate_direct(prompt, seed)
        else:
            textures = self._generate_decompose(prompt, seed)

        # Apply tiling
        tiling_reports = {}
        if enable_tiling:
            for map_type, img in textures.items():
                textures[map_type] = self.tiler.make_tileable(img)
                tiling_reports[map_type] = self.tiler.verify_tileability(textures[map_type])

        # Save outputs
        safe_name = "".join(c if c.isalnum() or c in " _-" else "" for c in prompt)[:50]
        safe_name = safe_name.strip().replace(" ", "_") or "texture"
        mat_dir = output_dir / safe_name
        mat_dir.mkdir(parents=True, exist_ok=True)

        for map_type, img in textures.items():
            img.save(mat_dir / f"{map_type}.png")

        elapsed = time.time() - t0
        metadata = {
            "prompt": prompt,
            "preset": preset_name,
            "strategy": self.strategy,
            "seed": seed,
            "resolution": self.config.resolution,
            "maps_generated": list(textures.keys()),
            "tiling_enabled": enable_tiling,
            "generation_time_seconds": round(elapsed, 2),
        }
        with open(mat_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Pipeline complete in {elapsed:.1f}s — saved to {mat_dir}")
        return {
            "textures": textures,
            "metadata": metadata,
            "tiling_reports": tiling_reports,
            "output_dir": str(mat_dir),
        }

    def _generate_direct(self, prompt: str, seed: Optional[int]) -> Dict[str, Image.Image]:
        """Generate each PBR map directly via SDXL."""
        return self.engine.generate(prompt, seed=seed)

    def _generate_decompose(self, prompt: str, seed: Optional[int]) -> Dict[str, Image.Image]:
        """Generate albedo only, then decompose into PBR channels."""
        albedo = self.engine.generate_single(prompt, "albedo", seed)
        arr = __import__("numpy").array(albedo.convert("RGB")).astype(
            __import__("numpy").float32) / 255.0
        return {
            "albedo": albedo,
            "roughness": self.decomposer.estimate_roughness(arr),
            "metallic": self.decomposer.estimate_metallic(arr),
            "normal": self.decomposer.estimate_normal(arr),
        }

    def run_batch(self, prompts: List[str], **kwargs) -> List[Dict]:
        """Run pipeline for multiple prompts."""
        results = []
        for i, prompt in enumerate(prompts):
            logger.info(f"Batch [{i+1}/{len(prompts)}]: {prompt[:60]}")
            results.append(self.run(prompt, **kwargs))
        return results
