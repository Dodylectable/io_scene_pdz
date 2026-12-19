# ==========================================================================================
#   MODEL HANDLER
#       Builds a CAFF package's rendergraphs (models and levels) in Blender:
#
#           <package>                   : Collection per imported package
#             <rendergraph>             : Collection per rendergraph
#               <rendergraph>_Root      : Empty: Y-Up -> Z-Up, Centimeters -> Meters (Optional)
#                 <rendergraph>_Skeleton: Armature per ndSkeleton
#                   <rendergraph>_<n>   : Mesh per ndVertexBuffer2 skinned to the armature
#
#       Each mesh holds everything its vertex buffer draws with one material slot per shader parameter node above the draws.
#       Materials get the textures the game binds: The surface color (It's alpha drives Alpha when the game alpha tests the material) and the normal map
#       (Blender rebuilds its Z when it loads the two-channel image); The full shading pass' other samplers are added as unconnected image nodes.
#       Game data with no place in Blender (asset name, the declaration scales, node locations, samplers per pass) goes to the pdz property groups (pdz_ui.py).
# ==========================================================================================

import bpy, os, time, numpy as np

from ..pdz_common import GAME_PDZ, GAME_UNITS_TO_METERS, SHADER_PASS_FULL, TEXTURE_INDEX_DYNAMIC
from ..data_format_parsers.pdz_caff import CaffPackage
from ..data_format_parsers.pdz_rendergraph import RenderGraph, Mesh, Material, read_rendergraphs
from ..utilities import format_elapsed, create_space_root, new_material, set_custom_normals, invert_uv_map
from .skeleton_handler import build_skeleton, add_vertex_weights, attach_armature
from .texture_handler import TextureLibrary

# ------------------------------------------------------------------------------------------
# PACKAGES
# ------------------------------------------------------------------------------------------

def import_package(path: str, game: str = GAME_PDZ, name_filter: str = "", blender_space: bool = True, scale: float = GAME_UNITS_TO_METERS, import_skeleton: bool = True, import_textures: bool = True, recalculate_normals: bool = False, material_colors: bool = True) -> set[str]:
    """Every rendergraph of one package (or those whose asset name contains `name_filter`). `game` is the importer's Game choice;
    Perfect Dark Zero is the only one so far."""
    start = time.time()
    print(f"\nIMPORTING {path} ({game})")
    package = CaffPackage.from_file(path)
    graphs = read_rendergraphs(package, name_filter)
    print(f"[CAFF] {package.asset_count} assets, {len(graphs)} rendergraphs{f' matching {name_filter!r}' if name_filter else ''}")
    if not graphs:
        print("[CAFF] Nothing to import")
        return {'CANCELLED'}

    package_name = os.path.splitext(os.path.basename(path))[0].replace("_uncompressed", "")
    package_collection = bpy.data.collections.new(package_name)
    bpy.context.scene.collection.children.link(package_collection)
    library = TextureLibrary(package, package_name) if import_textures else None

    for graph in graphs: import_rendergraph(graph, package_name, package_collection, blender_space, scale, import_skeleton, recalculate_normals, material_colors, library)
    if library is not None:
        library.close()
        print(f"[TEX] {sum(1 for image in library.images.values() if image is not None)} images ({library.built} new)")
    print(f"[CAFF] Done in {format_elapsed(start)}")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# RENDERGRAPHS
# ------------------------------------------------------------------------------------------

def import_rendergraph(graph: RenderGraph, package_name: str, parent_collection: bpy.types.Collection, blender_space: bool, scale: float, import_skeleton: bool, recalculate_normals: bool, material_colors: bool, library: TextureLibrary | None) -> None:
    collection = bpy.data.collections.new(graph.stem)
    parent_collection.children.link(collection)
    root = create_space_root(graph.stem, collection, scale) if blender_space else None
    if root is not None: root.pdz.package, root.pdz.asset_name, root.pdz.asset_index = package_name, graph.name, graph.asset

    armatures: dict[tuple[int, int], tuple[bpy.types.Object, list[str]]] = {}
    bone_names: dict[tuple[int, int], list[str]] = {}
    for key, skeleton in graph.skeletons.items():
        names = [joint.name for joint in skeleton.joints]
        bone_names[key] = names
        if not import_skeleton or not skeleton.joints: continue
        name = f"{graph.stem}_Skeleton" if len(graph.skeletons) == 1 else f"{graph.stem}_Skeleton_{len(armatures)}"
        arm_obj, names = build_skeleton(skeleton, name, collection, root)
        arm_obj.pdz.package, arm_obj.pdz.asset_name, arm_obj.pdz.asset_index = package_name, graph.name, graph.asset
        armatures[key] = (arm_obj, names)
        bone_names[key] = names
        print(f"[SKEL] {arm_obj.name}: {len(skeleton.joints)} joints")

    faces = vertices = skinned = 0
    for mesh in graph.meshes:
        obj = build_mesh(graph, mesh, package_name, recalculate_normals, material_colors, library)
        collection.objects.link(obj)
        armature = armatures.get(mesh.skeleton)
        names = bone_names.get(mesh.skeleton)
        skinned += add_vertex_weights(obj, mesh.weights, names)
        if armature is not None and obj.vertex_groups: attach_armature(obj, armature[0])
        elif root is not None: obj.parent = root
        faces += len(mesh.faces)
        vertices += len(mesh.positions)

    for warning in graph.warnings: print(f"[WARN] {graph.stem}: {warning}")
    print(f"[RG] {graph.stem}: {len(graph.meshes)} meshes, {vertices} vertices, {faces} triangles, {skinned} skinned vertices")

# ------------------------------------------------------------------------------------------
# MESHES
# ------------------------------------------------------------------------------------------

def build_mesh(graph: RenderGraph, mesh: Mesh, package_name: str, recalculate_normals: bool, material_colors: bool, library: TextureLibrary | None) -> bpy.types.Object:
    data = bpy.data.meshes.new(mesh.name)
    data.from_pydata(mesh.positions, [], mesh.faces)

    for key in mesh.materials: data.materials.append(build_material(graph, graph.materials[key], package_name, material_colors, library))
    if mesh.face_materials: data.polygons.foreach_set("material_index", np.asarray(mesh.face_materials, dtype=np.int32))

    # Per-corner data comes from each corner's vertex. Set before validate() so a dropped duplicate face takes its corners with it.
    loop_vertices = np.zeros(len(data.loops), dtype=np.int32)
    data.loops.foreach_get("vertex_index", loop_vertices)
    for layer, uvs in sorted(mesh.uvs.items()):
        flipped = np.asarray([invert_uv_map(uv) for uv in uvs], dtype=np.float32)
        uv_layer = data.uv_layers.new(name=f"UVMap{layer}" if layer else "UVMap")
        uv_layer.data.foreach_set("uv", flipped[loop_vertices].ravel())
    if mesh.colors:
        colors = np.asarray(mesh.colors, dtype=np.float32) / 255.0
        attribute = data.color_attributes.new(name="Color", type='BYTE_COLOR', domain='POINT')
        attribute.data.foreach_set("color_srgb", colors.ravel())   # the bytes as stored, no color space conversion

    data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), dtype=bool))
    data.validate(clean_customdata=False)
    if mesh.normals and not recalculate_normals:
        normals = np.asarray(mesh.normals, dtype=np.float32)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(lengths > 1e-6, normals / np.maximum(lengths, 1e-6), (0.0, 1.0, 0.0))
        set_custom_normals(data, [tuple(n) for n in normals])
    data.update()

    obj = bpy.data.objects.new(mesh.name, data)
    props = obj.pdz
    props.package, props.asset_name, props.asset_index = package_name, graph.name, graph.asset
    props.node_section, props.node_offset = mesh.key
    props.position_scale, props.uv_scale, props.draw_count = mesh.position_scale, mesh.uv_scale, mesh.draw_count
    return obj

# ------------------------------------------------------------------------------------------
# MATERIALS
# ------------------------------------------------------------------------------------------

def describe_passes(material: Material, graph: RenderGraph, library: TextureLibrary | None) -> str:
    """'0: _0x076F6511, _0x0AD96561 | 6: engine 0x10004, _0x0AD96561 | 7: _0x076F6511' (texture names, or the engine buffer id)."""
    def label(index):
        if index >= TEXTURE_INDEX_DYNAMIC: return f"engine 0x{index:X}"
        asset = graph.texture_assets[index] if index < len(graph.texture_assets) else None
        texture = library.textures.get(asset) if library is not None and asset is not None else None
        return texture.stem if texture is not None else f"texture {index}"
    return " | ".join(f"{p}: {', '.join(label(i) for i in samplers)}" for p, samplers in sorted(material.passes.items()) if samplers)

def build_material(graph: RenderGraph, material: Material, package_name: str, material_colors: bool, library: TextureLibrary | None) -> bpy.types.Material:
    """The material of one shader parameter node. One made earlier for the same model with the same textures is reused (the same model
    imported again, or from another package); any other material of that name (another model's "lambert1") gets a numbered one."""
    existing = bpy.data.materials.get(material.name)
    if existing is not None and existing.pdz.asset_name == graph.name and existing.pdz.passes == describe_passes(material, graph, library): return existing
    blender_material = new_material(material.name, material_colors)
    props = blender_material.pdz
    props.package, props.asset_name = package_name, graph.name
    props.node_section, props.node_offset = material.key
    props.alpha_reference = material.alpha_reference
    props.passes = describe_passes(material, graph, library)
    if library is None: return blender_material

    def image_of(index):
        if index is None or index >= TEXTURE_INDEX_DYNAMIC or index >= len(graph.texture_assets): return None
        return library.image(graph.texture_assets[index])

    tree = blender_material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    if bsdf is None: return blender_material
    links = tree.links
    base_image, normal_image = image_of(material.base_color), image_of(material.normal_map)

    if base_image is not None:
        node = add_image_node(tree, base_image, "Base Color", (-700, 300))
        links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        props.base_color_texture = base_image.name
        # The game alpha tests these materials; the texture's own alpha looks better in Blender than a hard cut.
        if material.alpha_reference > 0.0: links.new(node.outputs["Alpha"], bsdf.inputs["Alpha"])

    if normal_image is not None:
        node = add_image_node(tree, normal_image, "Normal Map", (-900, -250))
        normal_map = tree.nodes.new("ShaderNodeNormalMap")
        normal_map.location = (-500, -250)
        links.new(node.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
        props.normal_texture = normal_image.name

    # The full pass's other samplers: their role is in the pixel shader, so they're only made available.
    used = {material.base_color, material.normal_map}
    y = -650
    for slot, index in enumerate(material.passes.get(SHADER_PASS_FULL, [])):
        if index in used: continue
        image = image_of(index)
        if image is None: continue
        add_image_node(tree, image, f"Sampler {slot}", (-700, y))
        used.add(index)
        y -= 300
    return blender_material

def add_image_node(tree: bpy.types.NodeTree, image: bpy.types.Image, label: str, location: tuple) -> bpy.types.Node:
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image, node.label, node.location = image, label, location
    return node
