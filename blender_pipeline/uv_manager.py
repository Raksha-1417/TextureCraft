"""
UVManager — UV Mapping Management
==================================
Handles UV unwrapping and projection for Blender objects.
"""
from __future__ import annotations
from typing import Optional

try:
    import bpy
    HAS_BPY = True
except ImportError:
    HAS_BPY = False


class UVManager:
    """Manages UV mapping for Blender objects."""

    METHODS = ["smart_project", "cube_project", "cylinder_project",
               "sphere_project", "unwrap"]

    def __init__(self, method: str = "smart_project", island_margin: float = 0.02):
        if not HAS_BPY:
            raise RuntimeError("UVManager requires Blender Python (bpy)")
        if method not in self.METHODS:
            raise ValueError(f"Unknown UV method '{method}'. Available: {self.METHODS}")
        self.method = method
        self.island_margin = island_margin

    def unwrap(self, obj_name: str, method: Optional[str] = None) -> None:
        """Apply UV unwrapping to an object."""
        method = method or self.method
        obj = bpy.data.objects.get(obj_name)
        if not obj:
            raise ValueError(f"Object '{obj_name}' not found")

        # Select and make active
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        # Enter edit mode, select all faces
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')

        if method == "smart_project":
            bpy.ops.uv.smart_project(
                island_margin=self.island_margin,
                angle_limit=1.15  # ~66 degrees
            )
        elif method == "cube_project":
            bpy.ops.uv.cube_project(cube_size=1.0)
        elif method == "cylinder_project":
            bpy.ops.uv.cylinder_project()
        elif method == "sphere_project":
            bpy.ops.uv.sphere_project()
        elif method == "unwrap":
            bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=self.island_margin)

        bpy.ops.object.mode_set(mode='OBJECT')

    def has_uv(self, obj_name: str) -> bool:
        """Check if object already has UV coordinates."""
        obj = bpy.data.objects.get(obj_name)
        if not obj or not hasattr(obj.data, 'uv_layers'):
            return False
        return len(obj.data.uv_layers) > 0

    def ensure_uv(self, obj_name: str) -> None:
        """Unwrap only if the object doesn't already have UVs."""
        if not self.has_uv(obj_name):
            self.unwrap(obj_name)

    def get_uv_info(self, obj_name: str) -> dict:
        """Return UV layer information for an object."""
        obj = bpy.data.objects.get(obj_name)
        if not obj:
            return {"error": f"Object '{obj_name}' not found"}
        layers = [l.name for l in obj.data.uv_layers] if hasattr(obj.data, 'uv_layers') else []
        return {
            "object": obj_name,
            "uv_layers": layers,
            "active_uv": obj.data.uv_layers.active.name if layers else None,
            "face_count": len(obj.data.polygons),
            "vertex_count": len(obj.data.vertices),
        }

    @staticmethod
    def generate_script(obj_name: str = "TC_Object",
                        method: str = "smart_project") -> str:
        """Generate standalone UV unwrap script."""
        return f'''import bpy
obj = bpy.data.objects["{obj_name}"]
bpy.ops.object.select_all(action='DESELECT')
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(island_margin=0.02) if "{method}" == "smart_project" \\
    else bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.02)
bpy.ops.object.mode_set(mode='OBJECT')
print(f"UV unwrap complete for {{obj.name}}")
'''
