"""
SceneBuilder — Blender Scene Construction
==========================================
Builds scenes with sample objects, lighting, camera, and environment.
Designed to run inside Blender's Python environment.
"""
from __future__ import annotations
from typing import Optional, List, Tuple
import math

try:
    import bpy
    import mathutils
    HAS_BPY = True
except ImportError:
    HAS_BPY = False


class SceneBuilder:
    """Builds Blender scenes with sample objects, lighting, and camera."""

    OBJECT_CREATORS = {
        "sphere": "_create_sphere",
        "cube": "_create_cube",
        "cylinder": "_create_cylinder",
        "torus": "_create_torus",
        "suzanne": "_create_suzanne",
        "plane": "_create_plane",
    }

    def __init__(self):
        if not HAS_BPY:
            raise RuntimeError("SceneBuilder requires Blender Python (bpy)")

    def clear_scene(self) -> None:
        """Remove all objects, materials, and images from the scene."""
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)
        # Clean orphan data
        for block in bpy.data.meshes:
            if block.users == 0:
                bpy.data.meshes.remove(block)
        for block in bpy.data.materials:
            if block.users == 0:
                bpy.data.materials.remove(block)

    def create_object(self, obj_type: str, name: Optional[str] = None,
                      location: Tuple[float, float, float] = (0, 0, 0),
                      scale: float = 1.0) -> str:
        """
        Create a sample 3D object.

        Parameters
        ----------
        obj_type : str
            One of: sphere, cube, cylinder, torus, suzanne, plane
        name : str, optional
            Custom object name.
        location : tuple
            XYZ position.
        scale : float
            Uniform scale factor.

        Returns
        -------
        str
            Name of the created object in Blender.
        """
        creator = self.OBJECT_CREATORS.get(obj_type.lower())
        if not creator:
            raise ValueError(f"Unknown object type '{obj_type}'. "
                           f"Available: {list(self.OBJECT_CREATORS.keys())}")
        
        getattr(self, creator)(location)
        obj = bpy.context.active_object
        if name:
            obj.name = name
        obj.scale = (scale, scale, scale)
        
        # Apply scale
        bpy.ops.object.transform_apply(scale=True)
        return obj.name

    def _create_sphere(self, location):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=64, ring_count=32, radius=1.0, location=location
        )
        bpy.ops.object.shade_smooth()

    def _create_cube(self, location):
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=location)

    def _create_cylinder(self, location):
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=64, radius=1.0, depth=2.0, location=location
        )
        bpy.ops.object.shade_smooth()

    def _create_torus(self, location):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=1.0, minor_radius=0.4,
            major_segments=48, minor_segments=24, location=location
        )
        bpy.ops.object.shade_smooth()

    def _create_suzanne(self, location):
        bpy.ops.mesh.primitive_monkey_add(size=1.5, location=location)
        # Add subdivision for smoother surface
        bpy.ops.object.modifier_add(type='SUBSURF')
        bpy.context.active_object.modifiers["Subdivision"].levels = 2
        bpy.ops.object.shade_smooth()

    def _create_plane(self, location):
        bpy.ops.mesh.primitive_plane_add(size=4.0, location=location)

    def setup_studio_lighting(self, strength: float = 1.0) -> None:
        """Create a 3-point studio lighting setup."""
        # Key light
        bpy.ops.object.light_add(type='AREA', location=(4, -3, 5))
        key = bpy.context.active_object
        key.name = "TC_KeyLight"
        key.data.energy = 200 * strength
        key.data.size = 3
        key.rotation_euler = (math.radians(45), 0, math.radians(30))

        # Fill light
        bpy.ops.object.light_add(type='AREA', location=(-3, -2, 3))
        fill = bpy.context.active_object
        fill.name = "TC_FillLight"
        fill.data.energy = 80 * strength
        fill.data.size = 4
        fill.rotation_euler = (math.radians(50), 0, math.radians(-45))

        # Rim / back light
        bpy.ops.object.light_add(type='AREA', location=(0, 4, 4))
        rim = bpy.context.active_object
        rim.name = "TC_RimLight"
        rim.data.energy = 120 * strength
        rim.data.size = 2
        rim.rotation_euler = (math.radians(-30), 0, math.radians(180))

    def setup_camera(self, distance: float = 3.0, elevation: float = 25.0,
                     azimuth: float = 45.0,
                     target: Tuple[float, float, float] = (0, 0, 0)) -> None:
        """Position camera looking at target from spherical coordinates."""
        elev_rad = math.radians(elevation)
        azim_rad = math.radians(azimuth)

        x = target[0] + distance * math.cos(elev_rad) * math.cos(azim_rad)
        y = target[1] + distance * math.cos(elev_rad) * math.sin(azim_rad)
        z = target[2] + distance * math.sin(elev_rad)

        bpy.ops.object.camera_add(location=(x, y, z))
        cam = bpy.context.active_object
        cam.name = "TC_Camera"

        # Point at target
        direction = mathutils.Vector(target) - cam.location
        rot_quat = direction.to_track_quat('-Z', 'Y')
        cam.rotation_euler = rot_quat.to_euler()

        bpy.context.scene.camera = cam

    def setup_environment(self, hdri_path: Optional[str] = None,
                          color: Tuple[float, float, float] = (0.05, 0.05, 0.05)) -> None:
        """Set up world environment — HDRI or solid color background."""
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("TC_World")
            bpy.context.scene.world = world
        world.use_nodes = True
        nodes = world.node_tree.nodes
        links = world.node_tree.links
        nodes.clear()

        output = nodes.new("ShaderNodeOutputWorld")
        output.location = (300, 0)
        bg = nodes.new("ShaderNodeBackground")
        bg.location = (0, 0)
        links.new(bg.outputs["Background"], output.inputs["Surface"])

        if hdri_path:
            env_tex = nodes.new("ShaderNodeTexEnvironment")
            env_tex.location = (-300, 0)
            env_tex.image = bpy.data.images.load(hdri_path)
            links.new(env_tex.outputs["Color"], bg.inputs["Color"])
            bg.inputs["Strength"].default_value = 1.0
        else:
            bg.inputs["Color"].default_value = (*color, 1.0)
            bg.inputs["Strength"].default_value = 1.0

    def build_showcase_scene(self, obj_type: str = "sphere",
                             obj_name: str = "TC_Object") -> str:
        """Build a complete showcase scene with object, lighting, and camera."""
        self.clear_scene()
        name = self.create_object(obj_type, name=obj_name)
        self.setup_studio_lighting()
        self.setup_camera()
        self.setup_environment()
        return name

    @staticmethod
    def generate_script(obj_type: str = "sphere", texture_dir: str = "") -> str:
        """Generate a standalone Blender Python script for scene setup."""
        return f'''import bpy, math, mathutils

# ── TextureCraft Scene Setup Script ──
# Clear scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# Create object
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0) \\
    if "{obj_type}" == "sphere" else \\
    bpy.ops.mesh.primitive_cube_add(size=2.0)
obj = bpy.context.active_object
obj.name = "TC_Object"
bpy.ops.object.shade_smooth()

# Studio lighting
for name, loc, energy, size, rot in [
    ("Key", (4,-3,5), 200, 3, (45,0,30)),
    ("Fill", (-3,-2,3), 80, 4, (50,0,-45)),
    ("Rim", (0,4,4), 120, 2, (-30,0,180))]:
    bpy.ops.object.light_add(type="AREA", location=loc)
    l = bpy.context.active_object
    l.name = f"TC_{{name}}"
    l.data.energy = energy
    l.data.size = size
    l.rotation_euler = tuple(math.radians(r) for r in rot)

# Camera
bpy.ops.object.camera_add(location=(2.5, -2.5, 1.5))
cam = bpy.context.active_object
d = mathutils.Vector((0,0,0)) - cam.location
cam.rotation_euler = d.to_track_quat("-Z","Y").to_euler()
bpy.context.scene.camera = cam

print("TextureCraft scene ready!")
'''
