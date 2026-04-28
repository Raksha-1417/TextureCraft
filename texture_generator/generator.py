"""
TextureEngine — Core Generative Texture Synthesis
==================================================
Leverages Stable Diffusion XL to produce high-resolution material textures
from natural-language prompts. Supports prompt engineering for PBR-specific
generation with material-aware negative prompts and optional SDXL refinement.

Architecture:
    1. Prompt enhancement — augments user prompt with PBR-specific keywords
    2. Base generation   — SDXL base model generates the initial texture
    3. Optional refine   — SDXL refiner sharpens high-frequency detail
    4. Post-processing   — color space normalization and quality checks
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Optional, Dict, List

import torch
import numpy as np
from PIL import Image
from loguru import logger

try:
    from diffusers import (
        StableDiffusionXLPipeline,
        StableDiffusionXLImg2ImgPipeline,
        DPMSolverMultistepScheduler,
    )
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False
    logger.warning("diffusers not installed — using mock generation mode")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TextureGenConfig, TEXTURE_DIR


# ── PBR Prompt Templates ────────────────────────────────────
PBR_PROMPT_TEMPLATES = {
    "albedo": (
        "seamless tileable PBR albedo texture of {prompt}, "
        "flat lighting, no shadows, diffuse color map, "
        "high resolution, photorealistic material surface, 8k texture"
    ),
    "roughness": (
        "seamless tileable PBR roughness map of {prompt}, "
        "grayscale, white is rough black is smooth, "
        "material surface detail, 8k texture map"
    ),
    "metallic": (
        "seamless tileable PBR metallic map of {prompt}, "
        "grayscale, white is metal black is dielectric, "
        "clean material classification, 8k texture map"
    ),
    "normal": (
        "seamless tileable PBR normal map of {prompt}, "
        "purple-blue dominant, surface displacement detail, "
        "tangent space normal map, 8k texture"
    ),
}


class TextureEngine:
    """
    Core texture generation engine built on Stable Diffusion XL.

    Produces high-resolution PBR-ready textures from text prompts with
    automatic prompt engineering for material-specific generation.

    Parameters
    ----------
    config : TextureGenConfig, optional
        Generation configuration. Uses defaults if not provided.

    Example
    -------
    >>> engine = TextureEngine()
    >>> result = engine.generate("weathered copper with green oxidation")
    >>> result["albedo"].save("copper_albedo.png")
    """

    def __init__(self, config: Optional[TextureGenConfig] = None):
        self.config = config or TextureGenConfig()
        self._pipe = None
        self._refiner = None
        self._device = self._resolve_device()
        self._dtype = torch.float16 if self.config.dtype == "float16" else torch.float32
        logger.info(f"TextureEngine initialized — device={self._device}, dtype={self._dtype}")

    # ── Device Resolution ────────────────────────────────────
    def _resolve_device(self) -> str:
        """Auto-detect the best available compute device."""
        requested = self.config.device
        if requested == "cuda" and torch.cuda.is_available():
            return "cuda"
        elif requested == "mps" and torch.backends.mps.is_available():
            return "mps"
        else:
            if requested != "cpu":
                logger.warning(f"Requested device '{requested}' unavailable, falling back to CPU")
            return "cpu"

    # ── Model Loading ────────────────────────────────────────
    def load_models(self) -> None:
        """
        Load SDXL base (and optionally refiner) into GPU memory.
        Uses DPM-Solver++ for faster, higher-quality sampling.
        """
        if not HAS_DIFFUSERS:
            logger.info("Mock mode — skipping model loading")
            return

        if self._pipe is not None:
            logger.info("Models already loaded")
            return

        logger.info(f"Loading SDXL base: {self.config.model_id}")
        t0 = time.time()

        self._pipe = StableDiffusionXLPipeline.from_pretrained(
            self.config.model_id,
            torch_dtype=self._dtype,
            variant="fp16" if self._dtype == torch.float16 else None,
            use_safetensors=True,
        )

        # Use DPM-Solver++ scheduler for quality + speed
        self._pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self._pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )

        self._pipe = self._pipe.to(self._device)

        # Memory optimizations
        if self._device == "cuda":
            self._pipe.enable_model_cpu_offload()

        logger.info(f"Base model loaded in {time.time() - t0:.1f}s")

        # Optional refiner
        if self.config.use_refiner and self.config.refiner_id:
            logger.info(f"Loading SDXL refiner: {self.config.refiner_id}")
            self._refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                self.config.refiner_id,
                torch_dtype=self._dtype,
                variant="fp16" if self._dtype == torch.float16 else None,
                use_safetensors=True,
            )
            self._refiner = self._refiner.to(self._device)
            logger.info("Refiner loaded")

    def unload_models(self) -> None:
        """Free GPU memory by unloading models."""
        self._pipe = None
        self._refiner = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Models unloaded, GPU memory freed")

    # ── Prompt Engineering ───────────────────────────────────
    def _enhance_prompt(self, prompt: str, map_type: str = "albedo") -> str:
        """
        Augment the user's natural-language prompt with PBR-specific
        generation cues for the requested map type.
        """
        template = PBR_PROMPT_TEMPLATES.get(map_type, PBR_PROMPT_TEMPLATES["albedo"])
        enhanced = template.format(prompt=prompt)
        logger.debug(f"Enhanced prompt [{map_type}]: {enhanced[:80]}...")
        return enhanced

    # ── Generation ───────────────────────────────────────────
    def generate_single(
        self,
        prompt: str,
        map_type: str = "albedo",
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate a single PBR texture map.

        Parameters
        ----------
        prompt : str
            Material description (e.g., "brushed steel with micro-scratches").
        map_type : str
            One of "albedo", "roughness", "metallic", "normal".
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        PIL.Image.Image
            Generated texture at configured resolution.
        """
        enhanced_prompt = self._enhance_prompt(prompt, map_type)

        # Mock mode for environments without GPU / diffusers
        if not HAS_DIFFUSERS or self._pipe is None:
            return self._generate_mock(prompt, map_type, seed)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self._device).manual_seed(seed)

        logger.info(f"Generating {map_type} map — steps={self.config.num_inference_steps}")
        t0 = time.time()

        result = self._pipe(
            prompt=enhanced_prompt,
            negative_prompt=self.config.negative_prompt,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.resolution,
            width=self.config.resolution,
            generator=generator,
        )
        image = result.images[0]

        # Optional refiner pass
        if self._refiner is not None:
            image = self._refiner(
                prompt=enhanced_prompt,
                image=image,
                num_inference_steps=15,
                strength=0.3,
            ).images[0]

        elapsed = time.time() - t0
        logger.info(f"Generated {map_type} in {elapsed:.1f}s")
        return image

    def generate(
        self,
        prompt: str,
        maps: Optional[List[str]] = None,
        seed: Optional[int] = None,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Image.Image]:
        """
        Generate a complete PBR texture set from a single prompt.

        Parameters
        ----------
        prompt : str
            Material description.
        maps : list of str, optional
            Which PBR maps to generate. Defaults to config.pbr_maps.
        seed : int, optional
            Base seed — each map uses seed + offset for consistency.
        output_dir : Path, optional
            Directory to save outputs. If None, images are returned only.

        Returns
        -------
        dict[str, PIL.Image.Image]
            Mapping of map_type → generated texture image.
        """
        maps = maps or self.config.pbr_maps
        results: Dict[str, Image.Image] = {}

        # Use consistent but varied seeds per map channel
        seed_offsets = {"albedo": 0, "roughness": 100, "metallic": 200, "normal": 300}

        for map_type in maps:
            map_seed = (seed + seed_offsets.get(map_type, 0)) if seed else None
            image = self.generate_single(prompt, map_type, map_seed)
            results[map_type] = image

        # Persist to disk if output_dir specified
        if output_dir:
            self._save_results(results, prompt, output_dir)

        return results

    # ── Mock Generator (No GPU Fallback) ─────────────────────
    def _generate_mock(
        self, prompt: str, map_type: str, seed: Optional[int] = None
    ) -> Image.Image:
        """
        Produce a procedural mock texture for testing without a GPU.
        Uses numpy noise patterns that approximate each PBR channel.
        """
        rng = np.random.RandomState(seed or 42)
        size = self.config.resolution

        if map_type == "albedo":
            # Warm-toned noise for albedo simulation
            base = rng.rand(size, size, 3).astype(np.float32)
            # Apply gentle gaussian-like smoothing via averaging
            kernel = 8
            for c in range(3):
                cumsum = np.cumsum(np.cumsum(base[:, :, c], axis=0), axis=1)
                padded = np.pad(cumsum, ((kernel, 0), (kernel, 0)), mode='constant')
                base[:, :, c] = (
                    padded[kernel:, kernel:]
                    - padded[:-kernel, kernel:]
                    - padded[kernel:, :-kernel]
                    + padded[:-kernel, :-kernel]
                ) / (kernel * kernel)
            base = np.clip(base * 255, 0, 255).astype(np.uint8)
            return Image.fromarray(base, "RGB")

        elif map_type == "roughness":
            # Grayscale mid-range roughness
            noise = rng.rand(size, size).astype(np.float32) * 0.4 + 0.3
            gray = np.clip(noise * 255, 0, 255).astype(np.uint8)
            return Image.fromarray(gray, "L")

        elif map_type == "metallic":
            # Grayscale — mostly dark (dielectric) with some bright spots
            noise = rng.rand(size, size).astype(np.float32) * 0.2
            gray = np.clip(noise * 255, 0, 255).astype(np.uint8)
            return Image.fromarray(gray, "L")

        elif map_type == "normal":
            # Flat normal map (128, 128, 255) with slight perturbation
            normal = np.ones((size, size, 3), dtype=np.float32)
            normal[:, :, 0] = 0.5 + rng.randn(size, size) * 0.05  # X
            normal[:, :, 1] = 0.5 + rng.randn(size, size) * 0.05  # Y
            normal[:, :, 2] = 1.0                                   # Z
            normal = np.clip(normal * 255, 0, 255).astype(np.uint8)
            return Image.fromarray(normal, "RGB")

        else:
            # Fallback — white noise
            noise = rng.randint(0, 256, (size, size, 3), dtype=np.uint8)
            return Image.fromarray(noise, "RGB")

    # ── Persistence ──────────────────────────────────────────
    def _save_results(
        self, results: Dict[str, Image.Image], prompt: str, output_dir: Path
    ) -> None:
        """Save generated PBR maps to disk with descriptive filenames."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create a filesystem-safe name from the prompt
        safe_name = "".join(c if c.isalnum() or c in " _-" else "" for c in prompt)
        safe_name = safe_name.strip().replace(" ", "_")[:60]

        for map_type, image in results.items():
            filename = f"{safe_name}_{map_type}.{self.config.save_format}"
            filepath = output_dir / filename
            image.save(filepath)
            logger.info(f"Saved {map_type} → {filepath}")

    # ── Context Manager ──────────────────────────────────────
    def __enter__(self):
        self.load_models()
        return self

    def __exit__(self, *args):
        self.unload_models()
