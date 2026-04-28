"""
TextureCraft — Module 4: Blender Integration
=============================================
Automated Blender pipeline for importing PBR textures, applying materials
to UV-mapped assets, and rendering high-quality outputs.

Public API:
    MaterialApplier  — Apply PBR texture sets to Blender objects
    SceneBuilder     — Build scenes with sample objects and lighting
    BlenderRenderer  — Render pipeline with Cycles/EEVEE support
    UVManager        — UV mapping management
    BlenderPipeline  — End-to-end orchestrator
"""

from blender_pipeline.material_applier import MaterialApplier
from blender_pipeline.scene_builder import SceneBuilder
from blender_pipeline.renderer import BlenderRenderer
from blender_pipeline.uv_manager import UVManager
from blender_pipeline.pipeline import BlenderPipeline

__all__ = [
    "MaterialApplier",
    "SceneBuilder",
    "BlenderRenderer",
    "UVManager",
    "BlenderPipeline",
]
