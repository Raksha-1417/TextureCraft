"""
MaterialApplier — PBR Material Application for Blender
=======================================================
Creates Principled BSDF shader node graphs and connects PBR texture maps
(albedo, roughness, metallic, normal) to Blender objects.

Designed to run inside Blender's Python environment (bpy).
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional
import json

# bpy is only available inside Blender's Python runtime
try:
    import bpy
    HAS_BPY = True
except ImportError:
    HAS_BPY = False


class MaterialApplier:
    """
    Applies PBR texture maps to Blender objects via Principled BSDF.

    Creates a complete shader node graph:
        Image Texture (Albedo)    → Base Color
        Image Texture (Roughness) → Roughness
        Image Texture (Metallic)  → Metallic
        Image Texture (Normal)    → Normal Map → Normal
    """

    PBR_MAP_CONNECTIONS = {
        "albedo":    {"node_input": "Base Color", "color_space": "sRGB"},
        "roughness": {"node_input": "Roughness",  "color_space": "Non-Color"},
        "metallic":  {"node_input": "Metallic",   "color_space": "Non-Color"},
        "normal":    {"node_input": "Normal",      "color_space": "Non-Color"},
    }

    def __init__(self):
        if not HAS_BPY:
            raise RuntimeError(
                "MaterialApplier requires Blender's Python environment (bpy). "
                "Run this script from within Blender or via `blender --python`."
            )

    def create_material(self, name: str, texture_dir: str,
                        maps: Optional[Dict[str, str]] = None) -> "bpy.types.Material":
        """
        Create a Principled BSDF material with PBR texture maps.

        Parameters
        ----------
        name : str
            Material name in Blender.
        texture_dir : str
            Directory containing PBR map files.
        maps : dict, optional
            Mapping of map_type → filename. Auto-detected if not provided.

        Returns
        -------
        bpy.types.Material
        """
        texture_dir = Path(texture_dir)
        if maps is None:
            maps = self._auto_detect_maps(texture_dir)

        # Create material
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links

        # Clear default nodes
        nodes.clear()

        # Create Principled BSDF
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (300, 0)

        # Create Material Output
        output = nodes.new("ShaderNodeOutputMaterial")
        output.location = (600, 0)
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

        # Add texture nodes for each PBR map
        y_offset = 300
        for i, (map_type, filename) in enumerate(maps.items()):
            filepath = texture_dir / filename
            if not filepath.exists():
                continue

            conn = self.PBR_MAP_CONNECTIONS.get(map_type)
            if not conn:
                continue

            # Create Image Texture node
            tex_node = nodes.new("ShaderNodeTexImage")
            tex_node.location = (-300, y_offset - i * 300)
            tex_node.image = bpy.data.images.load(str(filepath))
            tex_node.image.colorspace_settings.name = conn["color_space"]
            tex_node.label = f"{map_type.title()} Map"

            if map_type == "normal":
                # Insert Normal Map node between texture and BSDF
                normal_node = nodes.new("ShaderNodeNormalMap")
                normal_node.location = (0, y_offset - i * 300)
                links.new(tex_node.outputs["Color"], normal_node.inputs["Color"])
                links.new(normal_node.outputs["Normal"], bsdf.inputs["Normal"])
            else:
                links.new(tex_node.outputs["Color"], bsdf.inputs[conn["node_input"]])

        return mat

    def apply_to_object(self, obj_name: str, material: "bpy.types.Material") -> None:
        """Apply a material to a Blender object by name."""
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            raise ValueError(f"Object '{obj_name}' not found in scene")

        if obj.data.materials:
            obj.data.materials[0] = material
        else:
            obj.data.materials.append(material)

    def apply_from_directory(self, obj_name: str, texture_dir: str,
                             material_name: Optional[str] = None) -> "bpy.types.Material":
        """
        Convenience: create material from texture directory and apply to object.
        """
        mat_name = material_name or f"TC_{Path(texture_dir).stem}"
        mat = self.create_material(mat_name, texture_dir)
        self.apply_to_object(obj_name, mat)
        return mat

    def _auto_detect_maps(self, texture_dir: Path) -> Dict[str, str]:
        """Auto-detect PBR map files in a directory."""
        maps = {}
        for map_type in self.PBR_MAP_CONNECTIONS:
            for ext in ["png", "jpg", "exr", "tif"]:
                candidate = texture_dir / f"{map_type}.{ext}"
                if candidate.exists():
                    maps[map_type] = candidate.name
                    break
        return maps

    def create_material_standalone(self, name: str, texture_dir: str) -> dict:
        """
        Generate a Blender Python script string for material creation.
        Useful for exporting the node graph setup as a reproducible script.
        """
        texture_dir = Path(texture_dir)
        maps = self._auto_detect_maps(texture_dir)
        
        script_lines = [
            "import bpy",
            f"",
            f"# TextureCraft — Auto-generated PBR Material: {name}",
            f"mat = bpy.data.materials.new(name='{name}')",
            f"mat.use_nodes = True",
            f"nodes = mat.node_tree.nodes",
            f"links = mat.node_tree.links",
            f"nodes.clear()",
            f"",
            f"bsdf = nodes.new('ShaderNodeBsdfPrincipled')",
            f"bsdf.location = (300, 0)",
            f"output = nodes.new('ShaderNodeOutputMaterial')",
            f"output.location = (600, 0)",
            f"links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])",
        ]

        for i, (map_type, filename) in enumerate(maps.items()):
            conn = self.PBR_MAP_CONNECTIONS.get(map_type, {})
            y = 300 - i * 300
            script_lines.extend([
                f"",
                f"# {map_type.title()} map",
                f"tex_{map_type} = nodes.new('ShaderNodeTexImage')",
                f"tex_{map_type}.location = (-300, {y})",
                f"tex_{map_type}.image = bpy.data.images.load(r'{texture_dir / filename}')",
                f"tex_{map_type}.image.colorspace_settings.name = '{conn.get('color_space', 'sRGB')}'",
            ])
            if map_type == "normal":
                script_lines.extend([
                    f"normal_node = nodes.new('ShaderNodeNormalMap')",
                    f"normal_node.location = (0, {y})",
                    f"links.new(tex_{map_type}.outputs['Color'], normal_node.inputs['Color'])",
                    f"links.new(normal_node.outputs['Normal'], bsdf.inputs['Normal'])",
                ])
            else:
                script_lines.append(
                    f"links.new(tex_{map_type}.outputs['Color'], bsdf.inputs['{conn.get('node_input', 'Base Color')}'])"
                )

        return {"script": "\n".join(script_lines), "maps": maps}
