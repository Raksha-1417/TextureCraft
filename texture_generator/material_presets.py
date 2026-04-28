"""
MaterialPresets — Curated PBR Material Preset Library
=====================================================
Pre-configured material definitions for metals, wood, marble, fabric,
and industrial surfaces with optimized generation parameters.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MaterialPreset:
    """A curated PBR material preset with optimized generation hints."""
    name: str
    category: str
    prompt_base: str
    roughness_range: tuple = (0.0, 1.0)
    metallic_range: tuple = (0.0, 1.0)
    guidance_scale: float = 7.5
    negative_prompt_extra: str = ""
    tags: List[str] = field(default_factory=list)


class MaterialPresets:
    """Library of curated PBR material presets."""

    _PRESETS: Dict[str, MaterialPreset] = {
        # ── Metals ────────────────────────────────────────
        "brushed_steel": MaterialPreset(
            name="Brushed Steel", category="metal",
            prompt_base="brushed stainless steel surface with directional micro-scratches",
            roughness_range=(0.2, 0.5), metallic_range=(0.9, 1.0),
            guidance_scale=8.0, tags=["metal", "industrial", "steel"],
        ),
        "weathered_copper": MaterialPreset(
            name="Weathered Copper", category="metal",
            prompt_base="weathered copper surface with green patina oxidation",
            roughness_range=(0.4, 0.8), metallic_range=(0.6, 0.9),
            guidance_scale=7.5, tags=["metal", "aged", "copper"],
        ),
        "gold_polished": MaterialPreset(
            name="Polished Gold", category="metal",
            prompt_base="polished gold surface mirror-like finish",
            roughness_range=(0.0, 0.15), metallic_range=(0.95, 1.0),
            tags=["metal", "luxury", "gold"],
        ),
        "cast_iron": MaterialPreset(
            name="Cast Iron", category="metal",
            prompt_base="cast iron surface with subtle rust and pitting",
            roughness_range=(0.6, 0.9), metallic_range=(0.7, 0.85),
            tags=["metal", "industrial", "iron"],
        ),
        # ── Wood ──────────────────────────────────────────
        "oak_wood": MaterialPreset(
            name="Oak Wood", category="wood",
            prompt_base="natural oak wood grain surface polished finish",
            roughness_range=(0.3, 0.6), metallic_range=(0.0, 0.02),
            tags=["wood", "organic", "oak"],
        ),
        "walnut_wood": MaterialPreset(
            name="Walnut Wood", category="wood",
            prompt_base="dark walnut wood grain with rich warm tones",
            roughness_range=(0.25, 0.55), metallic_range=(0.0, 0.02),
            tags=["wood", "organic", "walnut"],
        ),
        "weathered_plank": MaterialPreset(
            name="Weathered Plank", category="wood",
            prompt_base="old weathered wood plank surface with cracks and nail holes",
            roughness_range=(0.7, 0.95), metallic_range=(0.0, 0.01),
            tags=["wood", "aged", "rustic"],
        ),
        # ── Stone / Marble ────────────────────────────────
        "white_marble": MaterialPreset(
            name="White Marble", category="marble",
            prompt_base="polished white Carrara marble with gray veining",
            roughness_range=(0.05, 0.2), metallic_range=(0.0, 0.05),
            tags=["stone", "marble", "luxury"],
        ),
        "black_marble": MaterialPreset(
            name="Black Marble", category="marble",
            prompt_base="polished black marble with gold veining",
            roughness_range=(0.05, 0.2), metallic_range=(0.0, 0.05),
            tags=["stone", "marble", "luxury"],
        ),
        "concrete": MaterialPreset(
            name="Concrete", category="stone",
            prompt_base="raw concrete surface with subtle aggregate texture",
            roughness_range=(0.7, 0.95), metallic_range=(0.0, 0.02),
            tags=["stone", "industrial", "concrete"],
        ),
        # ── Fabric ────────────────────────────────────────
        "denim": MaterialPreset(
            name="Denim", category="fabric",
            prompt_base="blue denim fabric weave texture close-up",
            roughness_range=(0.8, 1.0), metallic_range=(0.0, 0.0),
            tags=["fabric", "textile", "denim"],
        ),
        "leather": MaterialPreset(
            name="Leather", category="fabric",
            prompt_base="natural brown leather surface with fine grain texture",
            roughness_range=(0.4, 0.7), metallic_range=(0.0, 0.02),
            tags=["fabric", "leather", "organic"],
        ),
        "silk": MaterialPreset(
            name="Silk", category="fabric",
            prompt_base="smooth silk fabric surface with subtle sheen",
            roughness_range=(0.1, 0.3), metallic_range=(0.0, 0.05),
            tags=["fabric", "textile", "silk"],
        ),
        # ── Industrial ────────────────────────────────────
        "carbon_fiber": MaterialPreset(
            name="Carbon Fiber", category="industrial",
            prompt_base="carbon fiber weave pattern surface with clear coat",
            roughness_range=(0.1, 0.3), metallic_range=(0.0, 0.1),
            guidance_scale=8.5, tags=["industrial", "composite", "carbon"],
        ),
        "rubber": MaterialPreset(
            name="Rubber", category="industrial",
            prompt_base="black rubber surface with subtle texture grip pattern",
            roughness_range=(0.8, 1.0), metallic_range=(0.0, 0.0),
            tags=["industrial", "rubber"],
        ),
        "corrugated_metal": MaterialPreset(
            name="Corrugated Metal", category="industrial",
            prompt_base="corrugated galvanized metal sheet surface",
            roughness_range=(0.4, 0.7), metallic_range=(0.8, 0.95),
            tags=["metal", "industrial", "corrugated"],
        ),
    }

    @classmethod
    def get(cls, name: str) -> MaterialPreset:
        """Get a preset by name. Raises KeyError if not found."""
        if name not in cls._PRESETS:
            available = ", ".join(cls._PRESETS.keys())
            raise KeyError(f"Preset '{name}' not found. Available: {available}")
        return cls._PRESETS[name]

    @classmethod
    def list_all(cls) -> List[str]:
        return list(cls._PRESETS.keys())

    @classmethod
    def list_by_category(cls, category: str) -> List[str]:
        return [k for k, v in cls._PRESETS.items() if v.category == category]

    @classmethod
    def categories(cls) -> List[str]:
        return list(set(v.category for v in cls._PRESETS.values()))

    @classmethod
    def search(cls, query: str) -> List[MaterialPreset]:
        """Fuzzy search presets by name, category, or tags."""
        q = query.lower()
        return [v for v in cls._PRESETS.values()
                if q in v.name.lower() or q in v.category
                or any(q in t for t in v.tags)]
