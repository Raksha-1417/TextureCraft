"""
TextureCraft — Global Configuration
====================================
Central configuration hub for the entire TextureCraft pipeline.
All module-specific configs inherit from or reference this file.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import yaml


# ── Project Paths ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
TEXTURE_DIR = DATA_DIR / "textures"
MODEL_DIR = DATA_DIR / "models"
RENDER_DIR = PROJECT_ROOT / "renders"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

# Ensure directories exist
for _dir in [DATA_DIR, TEXTURE_DIR, MODEL_DIR, RENDER_DIR, NOTEBOOK_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ── Texture Generation Defaults ─────────────────────────────
@dataclass
class TextureGenConfig:
    """Configuration for Module 2 — Generative Texture Synthesis."""

    # Model
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    refiner_id: Optional[str] = "stabilityai/stable-diffusion-xl-refiner-1.0"
    use_refiner: bool = False  # Enable SDXL refiner for higher quality
    device: str = "cuda"       # "cuda", "mps", or "cpu"
    dtype: str = "float16"     # "float16" or "float32"

    # Generation
    resolution: int = 1024
    num_inference_steps: int = 40
    guidance_scale: float = 7.5
    negative_prompt: str = (
        "blurry, low quality, watermark, text, logo, "
        "distorted, noisy, oversaturated, cartoon, painting"
    )

    # PBR Map Generation
    pbr_maps: list = field(default_factory=lambda: [
        "albedo", "roughness", "metallic", "normal"
    ])

    # Tileability
    enable_tiling: bool = True
    tile_blend_width: int = 64  # pixels for seamless blending

    # Output
    output_dir: Path = TEXTURE_DIR
    save_format: str = "png"


# ── Blender Pipeline Defaults ───────────────────────────────
@dataclass
class BlenderConfig:
    """Configuration for Module 4 — Blender Integration."""

    # Rendering
    render_engine: str = "CYCLES"        # "CYCLES" or "BLENDER_EEVEE"
    render_samples: int = 256
    render_resolution_x: int = 1920
    render_resolution_y: int = 1080
    use_denoising: bool = True
    use_gpu: bool = True

    # Scene
    default_objects: list = field(default_factory=lambda: [
        "sphere", "cube", "cylinder", "torus", "suzanne"
    ])
    hdri_path: Optional[str] = None      # Path to HDRI for environment lighting
    camera_distance: float = 3.0
    camera_elevation: float = 25.0       # degrees

    # UV Mapping
    uv_method: str = "smart_project"     # "smart_project", "cube_project", "unwrap"
    uv_island_margin: float = 0.02

    # Output
    output_dir: Path = RENDER_DIR
    output_format: str = "PNG"


# ── Evaluation Defaults ─────────────────────────────────────
@dataclass
class EvalConfig:
    """Configuration for Module 5 — Evaluation Framework."""

    # CLIP Model
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # Visual Quality Thresholds
    min_realism_score: float = 0.6
    max_artifact_score: float = 0.3
    min_tileability_score: float = 0.7

    # PBR Coherence
    roughness_range: tuple = (0.0, 1.0)
    metallic_range: tuple = (0.0, 1.0)
    normal_map_magnitude_range: tuple = (0.3, 1.0)

    # Report
    report_dir: Path = PROJECT_ROOT / "evaluation" / "reports"
    report_format: str = "json"  # "json", "html", "pdf"


# ── Master Config ───────────────────────────────────────────
@dataclass
class TextureCraftConfig:
    """Master configuration aggregating all module configs."""
    texture_gen: TextureGenConfig = field(default_factory=TextureGenConfig)
    blender: BlenderConfig = field(default_factory=BlenderConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "TextureCraftConfig":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        config = cls()
        if "texture_gen" in data:
            for k, v in data["texture_gen"].items():
                setattr(config.texture_gen, k, v)
        if "blender" in data:
            for k, v in data["blender"].items():
                setattr(config.blender, k, v)
        if "evaluation" in data:
            for k, v in data["evaluation"].items():
                setattr(config.evaluation, k, v)
        return config

    def to_yaml(self, path: str) -> None:
        """Persist configuration to a YAML file."""
        import dataclasses
        data = {}
        for section_name in ["texture_gen", "blender", "evaluation"]:
            section = getattr(self, section_name)
            section_dict = dataclasses.asdict(section)
            # Convert Path objects to strings
            for k, v in section_dict.items():
                if isinstance(v, Path):
                    section_dict[k] = str(v)
            data[section_name] = section_dict
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
