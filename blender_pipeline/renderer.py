"""
BlenderRenderer — Render Pipeline
==================================
Configures Cycles/EEVEE rendering and produces high-quality outputs.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple, List
import time

try:
    import bpy
    HAS_BPY = True
except ImportError:
    HAS_BPY = False


class BlenderRenderer:
    """Configures and executes Blender rendering pipeline."""

    def __init__(self, engine: str = "CYCLES", samples: int = 256,
                 resolution: Tuple[int, int] = (1920, 1080),
                 use_denoising: bool = True, use_gpu: bool = True):
        if not HAS_BPY:
            raise RuntimeError("BlenderRenderer requires Blender Python (bpy)")
        self.engine = engine
        self.samples = samples
        self.resolution = resolution
        self.use_denoising = use_denoising
        self.use_gpu = use_gpu

    def configure(self) -> None:
        """Apply render settings to current Blender scene."""
        scene = bpy.context.scene
        scene.render.engine = self.engine
        scene.render.resolution_x = self.resolution[0]
        scene.render.resolution_y = self.resolution[1]
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_depth = '16'

        if self.engine == "CYCLES":
            cycles = scene.cycles
            cycles.samples = self.samples
            cycles.use_denoising = self.use_denoising
            cycles.denoiser = 'OPENIMAGEDENOISE'

            if self.use_gpu:
                cycles.device = 'GPU'
                prefs = bpy.context.preferences.addons.get('cycles')
                if prefs:
                    cprefs = prefs.preferences
                    cprefs.refresh_devices()
                    for dev in cprefs.devices:
                        dev.use = True

        elif self.engine == "BLENDER_EEVEE":
            eevee = scene.eevee
            eevee.taa_render_samples = min(self.samples, 64)
            eevee.use_ssr = True
            eevee.use_gtao = True

    def render(self, output_path: str, animation: bool = False) -> str:
        """Execute render and save to file."""
        self.configure()
        output_path = str(Path(output_path).resolve())
        bpy.context.scene.render.filepath = output_path

        t0 = time.time()
        if animation:
            bpy.ops.render.render(animation=True)
        else:
            bpy.ops.render.render(write_still=True)
        elapsed = time.time() - t0

        print(f"Render complete in {elapsed:.1f}s → {output_path}")
        return output_path

    def render_turntable(self, output_dir: str, frames: int = 36,
                         obj_name: str = "TC_Object") -> List[str]:
        """Render a turntable animation of an object (360° rotation)."""
        import math
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.configure()

        obj = bpy.data.objects.get(obj_name)
        if not obj:
            raise ValueError(f"Object '{obj_name}' not found")

        paths = []
        for i in range(frames):
            angle = (2 * math.pi * i) / frames
            obj.rotation_euler = (0, 0, angle)
            path = str(output_dir / f"turntable_{i:03d}.png")
            bpy.context.scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            paths.append(path)

        return paths

    def render_multi_angle(self, output_dir: str,
                           angles: Optional[List[Tuple[float, float]]] = None) -> List[str]:
        """Render from multiple camera angles."""
        import math, mathutils
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.configure()

        if angles is None:
            angles = [(25, 45), (25, 135), (25, 225), (25, 315),
                      (60, 45), (0, 0)]  # elev, azimuth pairs

        cam = bpy.context.scene.camera
        if not cam:
            raise ValueError("No camera in scene")

        paths = []
        distance = 3.0
        for i, (elev, azim) in enumerate(angles):
            er, ar = math.radians(elev), math.radians(azim)
            x = distance * math.cos(er) * math.cos(ar)
            y = distance * math.cos(er) * math.sin(ar)
            z = distance * math.sin(er)
            cam.location = (x, y, z)
            d = mathutils.Vector((0, 0, 0)) - cam.location
            cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

            path = str(output_dir / f"angle_{i:02d}_e{int(elev)}_a{int(azim)}.png")
            bpy.context.scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            paths.append(path)

        return paths

    @staticmethod
    def generate_script(engine: str = "CYCLES", samples: int = 256,
                        output_path: str = "//render.png") -> str:
        """Generate standalone render configuration script."""
        return f'''import bpy
# TextureCraft Render Configuration
scene = bpy.context.scene
scene.render.engine = "{engine}"
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.filepath = r"{output_path}"
scene.cycles.samples = {samples}
scene.cycles.use_denoising = True
bpy.ops.render.render(write_still=True)
print("Render complete!")
'''
