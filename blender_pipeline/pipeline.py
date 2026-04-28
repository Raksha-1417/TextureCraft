"""
BlenderPipeline — End-to-End Blender Integration Orchestrator
==============================================================
Orchestrates: scene setup → UV mapping → material application → rendering.
Can run inside Blender or generate standalone scripts for external execution.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional, List, Dict
import json, time

try:
    import bpy
    HAS_BPY = True
except ImportError:
    HAS_BPY = False

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BlenderConfig, RENDER_DIR


class BlenderPipeline:
    """
    End-to-end orchestrator for Blender integration.

    Two execution modes:
    1. **Live mode** — runs inside Blender (bpy available)
    2. **Script mode** — generates .py scripts for blender --python execution
    """

    def __init__(self, config: Optional[BlenderConfig] = None):
        self.config = config or BlenderConfig()
        self.live_mode = HAS_BPY

    def run(self, texture_dir: str, obj_type: str = "sphere",
            material_name: Optional[str] = None,
            output_dir: Optional[str] = None) -> Dict:
        """
        Execute the full Blender pipeline.

        Parameters
        ----------
        texture_dir : str
            Path to directory containing PBR texture maps.
        obj_type : str
            Type of sample object (sphere, cube, etc.).
        material_name : str, optional
            Name for the Blender material.
        output_dir : str, optional
            Render output directory.

        Returns
        -------
        dict with keys: object_name, material_name, render_path, script
        """
        texture_dir = Path(texture_dir)
        output_dir = Path(output_dir or self.config.output_dir)
        mat_name = material_name or f"TC_{texture_dir.stem}"

        if self.live_mode:
            return self._run_live(texture_dir, obj_type, mat_name, output_dir)
        else:
            return self._generate_full_script(texture_dir, obj_type, mat_name, output_dir)

    def _run_live(self, texture_dir: Path, obj_type: str,
                  mat_name: str, output_dir: Path) -> Dict:
        """Execute pipeline directly inside Blender."""
        from blender_pipeline.scene_builder import SceneBuilder
        from blender_pipeline.uv_manager import UVManager
        from blender_pipeline.material_applier import MaterialApplier
        from blender_pipeline.renderer import BlenderRenderer

        t0 = time.time()

        # 1. Build scene
        scene = SceneBuilder()
        obj_name = scene.build_showcase_scene(obj_type)

        # 2. UV mapping
        uv = UVManager(method=self.config.uv_method,
                       island_margin=self.config.uv_island_margin)
        uv.ensure_uv(obj_name)

        # 3. Apply material
        applier = MaterialApplier()
        material = applier.apply_from_directory(obj_name, str(texture_dir), mat_name)

        # 4. Render
        renderer = BlenderRenderer(
            engine=self.config.render_engine,
            samples=self.config.render_samples,
            resolution=(self.config.render_resolution_x, self.config.render_resolution_y),
            use_denoising=self.config.use_denoising,
            use_gpu=self.config.use_gpu,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        render_path = str(output_dir / f"{mat_name}_render.png")
        renderer.render(render_path)

        elapsed = time.time() - t0
        result = {
            "object_name": obj_name,
            "material_name": mat_name,
            "render_path": render_path,
            "elapsed_seconds": round(elapsed, 2),
            "mode": "live",
        }

        # Save metadata
        with open(output_dir / f"{mat_name}_metadata.json", "w") as f:
            json.dump(result, f, indent=2)

        return result

    def _generate_full_script(self, texture_dir: Path, obj_type: str,
                              mat_name: str, output_dir: Path) -> Dict:
        """Generate a complete standalone Blender script."""
        from blender_pipeline.scene_builder import SceneBuilder
        from blender_pipeline.material_applier import MaterialApplier

        scene_script = SceneBuilder.generate_script(obj_type, str(texture_dir))
        
        # Create material applier to get material script
        applier = MaterialApplier.__new__(MaterialApplier)
        applier.PBR_MAP_CONNECTIONS = MaterialApplier.PBR_MAP_CONNECTIONS
        mat_result = applier.create_material_standalone(mat_name, str(texture_dir))

        render_script = BlenderRenderer.generate_script(
            self.config.render_engine, self.config.render_samples,
            str(output_dir / f"{mat_name}_render.png")
        ) if HAS_BPY else ""

        # Combine into full script
        full_script = f'''#!/usr/bin/env python3
"""
TextureCraft — Auto-Generated Blender Pipeline Script
Run with: blender --background --python this_script.py
"""
import bpy, math, mathutils, sys

print("=" * 60)
print("TextureCraft Blender Pipeline")
print("=" * 60)

# ── STEP 1: Scene Setup ──
{scene_script}

# ── STEP 2: UV Unwrap ──
obj = bpy.data.objects["TC_Object"]
bpy.ops.object.select_all(action='DESELECT')
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(island_margin=0.02)
bpy.ops.object.mode_set(mode='OBJECT')

# ── STEP 3: Material Application ──
{mat_result["script"]}
obj.data.materials.append(mat)

# ── STEP 4: Render ──
scene = bpy.context.scene
scene.render.engine = "{self.config.render_engine}"
scene.render.resolution_x = {self.config.render_resolution_x}
scene.render.resolution_y = {self.config.render_resolution_y}
scene.render.filepath = r"{output_dir / f'{mat_name}_render.png'}"
if scene.render.engine == "CYCLES":
    scene.cycles.samples = {self.config.render_samples}
    scene.cycles.use_denoising = True
bpy.ops.render.render(write_still=True)

print("Pipeline complete!")
'''
        # Save script
        output_dir.mkdir(parents=True, exist_ok=True)
        script_path = output_dir / f"{mat_name}_pipeline.py"
        with open(script_path, "w") as f:
            f.write(full_script)

        return {
            "script_path": str(script_path),
            "script": full_script,
            "mode": "script",
            "run_command": f"blender --background --python {script_path}",
        }

    def run_batch(self, texture_dirs: List[str], obj_types: Optional[List[str]] = None,
                  output_dir: Optional[str] = None) -> List[Dict]:
        """Process multiple texture sets."""
        obj_types = obj_types or ["sphere"] * len(texture_dirs)
        results = []
        for i, (tdir, otype) in enumerate(zip(texture_dirs, obj_types)):
            print(f"Batch [{i+1}/{len(texture_dirs)}]: {tdir}")
            results.append(self.run(tdir, otype, output_dir=output_dir))
        return results
