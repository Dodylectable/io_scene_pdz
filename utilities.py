# ==========================================================================================
#   SHARED HELPERS
#       Blender helpers (the scaled root empty, materials, custom normals) and the generic data helpers every part of the add-on uses (primitive -> triangle conversion, UV flips).
#       Scene BUILDING lives in data_handlers/; Binary reading in io.py; Engine constants in pdz_common.py.
# ==========================================================================================

import bpy, math, random, time

from .pdz_common import PRIM_TRIANGLE_LIST, PRIM_TRIANGLE_FAN, PRIM_TRIANGLE_STRIP, PRIM_QUAD_LIST

IS_BLENDER_4_1 = bpy.app.version >= (4, 1, 0)

RARE_SPACE_ROOT = "rare_space_root"
"""Custom property on the root empty an importer puts a model under to show it in Blender's orientation and scale. Exporters work relative to it so a file keeps the game's own coordinates."""

# ------------------------------------------------------------------------------------------
# DATA HELPERS
# ------------------------------------------------------------------------------------------

def index_count(primitive_type: int, primitive_count: int) -> int:
    """Indices a draw reads for its primitive count (0 for a primitive type that isn't a triangle or quad list)."""
    if primitive_type == PRIM_TRIANGLE_LIST: return 3 * primitive_count
    if primitive_type in (PRIM_TRIANGLE_FAN, PRIM_TRIANGLE_STRIP): return primitive_count + 2
    if primitive_type == PRIM_QUAD_LIST: return 4 * primitive_count
    return 0

def triangles_from_indices(indices, primitive_type: int) -> list[tuple[int, int, int]]:
    """Triangles of one draw in the order the GPU builds them (counter-clockwise front faces in the file's space). Strips alternate their winding and use repeated indices to stitch separate runs together; those degenerate triangles are dropped."""
    triangles = []
    if primitive_type == PRIM_TRIANGLE_LIST:
        for i in range(0, len(indices) - 2, 3): triangles.append((indices[i], indices[i + 1], indices[i + 2]))
    elif primitive_type == PRIM_TRIANGLE_STRIP:
        for i in range(len(indices) - 2):
            a, b, c = indices[i], indices[i + 1], indices[i + 2]
            if a == b or b == c or a == c: continue
            triangles.append((a, b, c) if i % 2 == 0 else (b, a, c))
    elif primitive_type == PRIM_TRIANGLE_FAN:
        for i in range(1, len(indices) - 1): triangles.append((indices[0], indices[i], indices[i + 1]))
    elif primitive_type == PRIM_QUAD_LIST:
        for i in range(0, len(indices) - 3, 4):
            triangles.append((indices[i], indices[i + 1], indices[i + 2]))
            triangles.append((indices[i], indices[i + 2], indices[i + 3]))
    return [t for t in triangles if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]]

def invert_uv_map(uv: tuple[float, float]) -> tuple[float, float]:
    """Direct3D puts texture V = 0 at the top of the image, Blender at the bottom."""
    return (uv[0], 1.0 - uv[1])

def asset_stem(asset_name: str) -> str:
    """'d:\\librarian\\...\\Magnum_JD_BIND6a.mb.bin' -> 'Magnum_JD_BIND6a': the leaf name without its export extensions."""
    leaf = asset_name.replace("\\", "/").rsplit("/", 1)[-1]
    for suffix in (".bin", ".mb", ".ma"):
        if leaf.lower().endswith(suffix): leaf = leaf[:-len(suffix)]
    return leaf or "rendergraph"

# ------------------------------------------------------------------------------------------
# SCENE
# ------------------------------------------------------------------------------------------

def format_elapsed(start_time: float) -> str:
    """'3 minutes and 12.40 seconds', or just '4.21 seconds'."""
    elapsed = time.time() - start_time
    minutes, seconds = int(elapsed // 60), elapsed % 60
    if minutes > 0: return f"{minutes} minute{'s' if minutes > 1 else ''} and {seconds:.2f} seconds"
    return f"{seconds:.2f} seconds"

def create_space_root(name: str, collection: bpy.types.Collection, scale: float) -> bpy.types.Object:
    """A `<name>_Root` empty that stands the game's Y-up model up in Blender's Z-up space and scales it to meters. Marked RARE_SPACE_ROOT so a future exporter can write positions relative to it and keep the game's coordinates."""
    root = bpy.data.objects.new(f"{name}_Root", None)
    root.empty_display_type, root.empty_display_size = 'ARROWS', 0.25
    root.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    root.scale = (scale, scale, scale)
    root[RARE_SPACE_ROOT] = True
    collection.objects.link(root)
    return root

def new_material(name: str, assign_color: bool) -> bpy.types.Material:
    """A new node material (Blender adds a number when the name is taken), with a random color when `assign_color` is on."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    if assign_color:
        color = (random.random(), random.random(), random.random(), 1.0)
        material.diffuse_color = color
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        if bsdf: bsdf.inputs["Base Color"].default_value = color
    return material

def set_custom_normals(mesh: bpy.types.Mesh, normals: list) -> None:
    """Per-vertex custom split normals (4.1+ dropped use_auto_smooth; before it, smoothing must be on for them to show)."""
    if not IS_BLENDER_4_1: mesh.use_auto_smooth = True
    mesh.normals_split_custom_set_from_vertices(normals)
