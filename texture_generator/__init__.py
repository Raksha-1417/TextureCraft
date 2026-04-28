"""
TextureCraft — Module 2: Generative Texture Synthesis
=====================================================
Generates physically-based rendering (PBR) material maps from text prompts
using Stable Diffusion XL with specialized PBR decomposition and tileability.

Public API:
    TextureEngine       — Main generation engine
    PBRDecomposer       — Decomposes diffuse textures into PBR map channels
    TileProcessor       — Makes textures seamlessly tileable
    MaterialPresets      — Curated material preset library
    TexturePipeline      — End-to-end orchestrator
"""

from texture_generator.generator import TextureEngine
from texture_generator.pbr_decomposer import PBRDecomposer
from texture_generator.tiling import TileProcessor
from texture_generator.material_presets import MaterialPresets, MaterialPreset
from texture_generator.pipeline import TexturePipeline

__all__ = [
    "TextureEngine",
    "PBRDecomposer",
    "TileProcessor",
    "MaterialPresets",
    "MaterialPreset",
    "TexturePipeline",
]
