# ==========================================================================================
#   UI AND PROPERTY GROUPS
#       Game data that Blender has no place for, kept on the imported datablocks:
#           Object.pdz      package, asset, vertex buffer node, declaration scales
#           Bone.pdz        joint index, mirror joint, flags, local offset
#           Material.pdz    package, asset, shader parameter node, alpha test, textures per pass
#           Image.pdz       package, texture asset, format, kind, size, levels, hash name, checksum
#       and the panels that show them (Object, Bone and Material properties, Image editor sidebar).
# ==========================================================================================

import bpy
from bpy.props import StringProperty, IntProperty, FloatProperty, FloatVectorProperty, PointerProperty
from bpy.types import PropertyGroup, Panel

# ------------------------------------------------------------------------------------------
# PROPERTY GROUPS
# ------------------------------------------------------------------------------------------

class PDZObjectProperties(PropertyGroup):
    package: StringProperty(name="Package", description="The package (.pkg) the object was imported from") # type: ignore
    asset_name: StringProperty(name="Asset", description="The rendergraph asset's name inside the package (the game's export path)") # type: ignore
    asset_index: IntProperty(name="Asset Index", description="The asset's 0-based index in the package", default=-1) # type: ignore
    node_section: IntProperty(name="Node Section", description="Section of the vertex buffer node the mesh comes from (0-based)", default=-1) # type: ignore
    node_offset: IntProperty(name="Node Offset", description="Offset of that node in its section", default=-1) # type: ignore
    position_scale: FloatProperty(name="Position Scale", description="The declaration's position scale: 16-bit positions are multiplied by it", default=1.0, precision=8) # type: ignore
    uv_scale: FloatProperty(name="UV Scale", description="The declaration's texture coordinate scale (0 when the shader has no such constant)", default=0.0, precision=8) # type: ignore
    draw_count: IntProperty(name="Draws", description="Draw calls of the mesh", default=0) # type: ignore

class PDZBoneProperties(PropertyGroup):
    joint_index: IntProperty(name="Joint Index", description="The joint's index in its skeleton (what the skinning palette points at)", default=-1) # type: ignore
    mirror: StringProperty(name="Mirror", description="The joint on the other side of the body (stored on one side only)") # type: ignore
    flags: IntProperty(name="Flags", description="The joint's flags (meaning unknown)", default=0) # type: ignore
    local_offset: FloatVectorProperty(name="Local Offset", description="The joint's stored offset from its parent (game units)", size=3) # type: ignore

class PDZMaterialProperties(PropertyGroup):
    package: StringProperty(name="Package") # type: ignore
    asset_name: StringProperty(name="Asset") # type: ignore
    node_section: IntProperty(name="Node Section", description="Section of the shader parameter node the material stands for (0-based)", default=-1) # type: ignore
    node_offset: IntProperty(name="Node Offset", description="Offset of that node in its section", default=-1) # type: ignore
    alpha_reference: FloatProperty(name="Alpha Reference", description="The game alpha tests the material when this isn't 0 (texels with any alpha are drawn); the color texture's alpha then drives the material's Alpha", default=0.0) # type: ignore
    base_color_texture: StringProperty(name="Color Texture", description="The image the game's color-only pass binds (the surface color)") # type: ignore
    normal_texture: StringProperty(name="Normal Texture", description="The image the game's normals pass binds (a two-channel normal map)") # type: ignore
    passes: StringProperty(name="Samplers", description="The textures each render pass binds, by sampler slot (pass: textures). Engine buffers are the game's own render targets") # type: ignore

class PDZImageProperties(PropertyGroup):
    package: StringProperty(name="Package", description="The package (.pkg) the texture was imported from") # type: ignore
    asset_name: StringProperty(name="Asset", description="The texture asset's name inside the package (the game's export path)") # type: ignore
    asset_index: IntProperty(name="Asset Index", description="The asset's 0-based index in the package", default=-1) # type: ignore
    format: StringProperty(name="Format", description="The texture's format on the console") # type: ignore
    kind: IntProperty(name="Kind", description="0 = 2D texture, 4 = one image of a set of 2D textures", default=0) # type: ignore
    width: IntProperty(name="Width", default=0) # type: ignore
    height: IntProperty(name="Height", default=0) # type: ignore
    levels: IntProperty(name="Mip Levels", description="Mip levels stored in the package (only the base level is imported)", default=0) # type: ignore
    image_index: IntProperty(name="Image Index", description="The image's index in a set of 2D textures (0 for a plain 2D texture)", default=0) # type: ignore
    texture_name: StringProperty(name="Texture Name", description="The texture's hash name (several different textures can share one)") # type: ignore
    checksum: StringProperty(name="Checksum", description="CRC-32 of the decoded base level: an image with the same name, size, format and checksum is reused instead of imported again") # type: ignore

# ------------------------------------------------------------------------------------------
# PANELS
# ------------------------------------------------------------------------------------------

def draw_props(layout, props, names):
    layout.use_property_split, layout.use_property_decorate = True, False
    for name in names: layout.prop(props, name)

class PDZ_PT_object(Panel):
    bl_label = "Perfect Dark Zero"
    bl_idname = "PDZ_PT_object"
    bl_space_type, bl_region_type, bl_context = 'PROPERTIES', 'WINDOW', "object"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context): return context.object is not None and context.object.pdz.asset_name != ""

    def draw(self, context):
        names = ["package", "asset_name", "asset_index"]
        if context.object.type == 'MESH': names += ["node_section", "node_offset", "position_scale", "uv_scale", "draw_count"]
        draw_props(self.layout, context.object.pdz, names)

class PDZ_PT_bone(Panel):
    bl_label = "Perfect Dark Zero"
    bl_idname = "PDZ_PT_bone"
    bl_space_type, bl_region_type, bl_context = 'PROPERTIES', 'WINDOW', "bone"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context): return context.bone is not None and context.bone.pdz.joint_index >= 0
    def draw(self, context): draw_props(self.layout, context.bone.pdz, ["joint_index", "mirror", "flags", "local_offset"])

class PDZ_PT_material(Panel):
    bl_label = "Perfect Dark Zero"
    bl_idname = "PDZ_PT_material"
    bl_space_type, bl_region_type, bl_context = 'PROPERTIES', 'WINDOW', "material"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context): return context.material is not None and context.material.pdz.asset_name != ""
    def draw(self, context): draw_props(self.layout, context.material.pdz, ["package", "asset_name", "node_section", "node_offset", "alpha_reference", "base_color_texture", "normal_texture", "passes"])

class PDZ_PT_image(Panel):
    bl_label = "Perfect Dark Zero"
    bl_idname = "PDZ_PT_image"
    bl_space_type, bl_region_type, bl_category = 'IMAGE_EDITOR', 'UI', "Image"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        image = getattr(context.space_data, "image", None)
        return image is not None and image.pdz.asset_name != ""

    def draw(self, context): draw_props(self.layout, context.space_data.image.pdz, ["package", "asset_name", "asset_index", "format", "kind", "width", "height", "levels", "image_index", "texture_name", "checksum"])

# ------------------------------------------------------------------------------------------
# REGISTRATION
# ------------------------------------------------------------------------------------------

CLASSES = (PDZObjectProperties, PDZBoneProperties, PDZMaterialProperties, PDZImageProperties, PDZ_PT_object, PDZ_PT_bone, PDZ_PT_material, PDZ_PT_image)

def register_ui():
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.Object.pdz = PointerProperty(type=PDZObjectProperties)
    bpy.types.Bone.pdz = PointerProperty(type=PDZBoneProperties)
    bpy.types.Material.pdz = PointerProperty(type=PDZMaterialProperties)
    bpy.types.Image.pdz = PointerProperty(type=PDZImageProperties)

def unregister_ui():
    for owner in (bpy.types.Object, bpy.types.Bone, bpy.types.Material, bpy.types.Image):
        if hasattr(owner, "pdz"): del owner.pdz
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)
