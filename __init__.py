# ==========================================================================================
#   io_scene_pdz - PERFECT DARK ZERO MODDING PLUGIN
#       Operator definitions, menu wiring and registration.
#
#       The actual work lives elsewhere:
#           data_format_parsers/   binary readers, one module per format (no bpy)
#                                    pdz_caff           CAFF packages (.pkg): assets, sections, pointers
#                                    pdz_rendergraph    models and levels: scene graph, skeletons, meshes, materials
#                                    pdz_texture        textures: header, untiling, pixel formats
#           data_handlers/         Blender-side scene building:
#                                    model_handler      packages, rendergraphs, meshes, materials
#                                    skeleton_handler   armatures and skinning
#                                    texture_handler    2D textures as packed images (for the materials)
#           pdz_ui.py              property groups (Object/Bone/Material/Image .pdz) and panels
#           pdz_common.py          engine constants
#           utilities.py           shared helpers
#           io.py                  binary Reader / Writer
# ==========================================================================================

import bpy, bpy.utils.previews, os, traceback
from bpy_extras.io_utils import ImportHelper
from bpy.props import StringProperty, BoolProperty, FloatProperty, EnumProperty, CollectionProperty
from bpy.types import Operator, OperatorFileListElement

from .pdz_common import GAME_PDZ, GAME_UNITS_TO_METERS
from .pdz_ui import register_ui, unregister_ui
from .data_handlers.model_handler import import_package

custom_icons = None
"""Preview collection of the PNGs in icons/ (the game icons of the Game dropdown and the menu entry)."""

bl_info = {
    "name": "Perfect Dark Zero Modding Plugin",
    "description": "Import models, skeletons, levels, materials and textures of Perfect Dark Zero",
    "author": "Dodylectable",
    "blender": (4, 0, 0),
    "version": (1, 0, 0),
    "location": "File > Import",
    "support": "COMMUNITY",
    "category": "Import-Export"
}

# ==========================================================================================
# GAME DROPDOWN
# Left this for when I pay GoldenEye XBLA a visit, Maybe...
# ==========================================================================================

GAME_ITEMS_CACHE: list[tuple] = []
"""Blender shows custom icons in an EnumProperty only through an items callback, and the list it returns must stay referenced while the dropdown is open (Blender doesn't copy the strings) so the callback keeps it here."""

def get_game_enum_items(self, context) -> list[tuple]:
    """The games the importer reads (identifier, name, description, icon, number). (Only this game so far)"""
    global GAME_ITEMS_CACHE
    GAME_ITEMS_CACHE = [(GAME_PDZ, "Perfect Dark Zero", "Rare, 2005, Xbox 360", get_icon_by_id("pdz"), 0),]
    return GAME_ITEMS_CACHE

# ==========================================================================================
# SHARED OPERATOR MIXINS
# ==========================================================================================

class BatchImportHelper(ImportHelper):
    """ImportHelper that takes several files at once: select many in the file browser (Shift / Ctrl click, or A) and the importer runs
    once per file. A file that fails is reported and skipped; the rest still import."""
    files: CollectionProperty(name="File Path", type=OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'}) # type: ignore
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'}) # type: ignore

    option_order: tuple = ()
    """The order the options are drawn in within their group (empty = the order they're declared in)."""

    option_needs: dict = {}
    """{option: the option (or tuple of options) it needs}: an option is grayed out while one it needs is off."""

    @staticmethod
    def option_group(prop) -> int:
        """Every importer lays its options out the same way: the Game dropdown, the Blender Orientation + Scale toggle, the Scale it
        enables, then the names (text fields), the other values and last the checkboxes."""
        if prop.identifier == "game": return -1
        if prop.identifier == "blender_space": return 0
        if prop.identifier == "scale": return 1
        if prop.type == 'STRING': return 2
        if prop.type != 'BOOLEAN': return 3
        return 4

    def draw(self, context):
        layout = self.layout
        layout.use_property_split, layout.use_property_decorate = True, False
        props = self.properties.bl_rna.properties
        names = self.option_order or [prop.identifier for prop in props if prop.identifier != "rna_type" and not prop.is_hidden]
        names = sorted(names, key=lambda name: self.option_group(props[name])) # stable: option_order still decides within a group
        previous = None
        for name in names:
            group = self.option_group(props[name])
            if group == 4 and previous is not None and previous != 4: layout.separator()
            previous = group
            needs = self.option_needs.get(name, ())
            row = layout.row()
            row.enabled = all(getattr(self, need) for need in ((needs,) if isinstance(needs, str) else needs))
            row.prop(self, name)

    def import_paths(self) -> list[str]:
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] if self.directory else []
        return paths or [self.filepath]

    def run_batch(self, import_one, paths: list[str] | None = None) -> set[str]:
        """Call import_one(path) for every selected file (or `paths`); FINISHED when at least one import finished."""
        paths = self.import_paths() if paths is None else paths
        finished, failed = 0, []
        for path in paths:
            try: result = import_one(path)
            except Exception as error:
                traceback.print_exc()
                failed.append(f"{os.path.basename(path)}: {error}"); continue
            if result and 'FINISHED' in result: finished += 1
            else: failed.append(os.path.basename(path))
        if len(paths) > 1: self.report({'INFO'}, f"Imported {finished} of {len(paths)} files")
        for message in failed: self.report({'WARNING'}, f"Failed: {message}")
        return {'FINISHED'} if finished else {'CANCELLED'}

# ==========================================================================================
# IMPORTERS
# ==========================================================================================

class ImportPDZPackage(Operator, BatchImportHelper):
    """Import the models, skeletons and levels (rendergraphs) of Perfect Dark Zero packages: pdz/ASSETS/PackageData/*.pkg, compressed as shipped or already inflated"""
    bl_idname = "import_pdz.package"
    bl_label = "Perfect Dark Zero Package (.pkg)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".pkg"
    filter_glob: StringProperty(default="*.pkg", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the packages come from", items=get_game_enum_items) # type: ignore
    blender_space: BoolProperty(name="Blender Orientation + Scale", description="Stand each model up (the game is Y up) and scale it to meters under a <name>_Root empty. Off = the game's own coordinates (centimeters, Y up)", default=True) # type: ignore
    scale: FloatProperty(name="Scale", description="Blender units per game unit (1/100: the game works in centimeters)", default=GAME_UNITS_TO_METERS, min=1e-6, max=1.0, precision=6) # type: ignore
    name_filter: StringProperty(name="Name Contains", description="Only the rendergraphs whose asset name contains this text (case-insensitive); empty = all of them. Level packages hold hundreds", default="") # type: ignore
    import_skeleton: BoolProperty(name="Import Skeleton", description="An armature per skeleton, with the meshes skinned to it", default=True) # type: ignore
    import_textures: BoolProperty(name="Import Textures", description="Give the materials the textures the game binds (color and its alpha, normal map; the other samplers as unconnected image nodes), packed into the .blend", default=True) # type: ignore
    recalculate_normals: BoolProperty(name="Recalculate Normals", description="Ignore the normals stored in the file and let Blender calculate smooth ones (off = the game's normals, hard edges included)", default=False) # type: ignore
    material_colors: BoolProperty(name="Assign Material Colors", description="Assign random colors to the model's materials to help with distinguishing submeshes", default=True) # type: ignore

    option_order = ("blender_space", "scale", "name_filter", "import_skeleton", "import_textures", "recalculate_normals", "material_colors")
    option_needs = {"scale": "blender_space"}

    def execute(self, context): return self.run_batch(lambda path: import_package(path, self.game, self.name_filter, self.blender_space, self.scale, self.import_skeleton, self.import_textures, self.recalculate_normals, self.material_colors))

# ==========================================================================================
# ICONS
# ==========================================================================================

def register_icons():
    """Load every PNG in icons/ into the preview collection, named after its file (pdz.png -> "pdz")."""
    global custom_icons
    icon_dir = os.path.join(os.path.dirname(__file__), "icons")
    pcoll = bpy.utils.previews.new()
    if os.path.exists(icon_dir):
        for image in os.listdir(icon_dir):
            if image.endswith(".png"): pcoll.load(os.path.splitext(image)[0], os.path.join(icon_dir, image), 'IMAGE')
    custom_icons = pcoll

def unregister_icons():
    global custom_icons
    if custom_icons:
        bpy.utils.previews.remove(custom_icons)
        custom_icons = None

def get_icon_by_id(icon_name: str) -> int:
    """The icon_value of a custom icon, or 0 (no icon) when it isn't loaded."""
    if custom_icons and icon_name in custom_icons: return custom_icons[icon_name].icon_id
    return 0

# ==========================================================================================
# MENUS AND REGISTRATION
# ==========================================================================================

def menu_func_import(self, context): self.layout.operator(ImportPDZPackage.bl_idname, text=ImportPDZPackage.bl_label, icon_value=get_icon_by_id("pdz"))

CLASSES = (ImportPDZPackage,)

def register():
    register_icons()
    register_ui()
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)

def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)
    unregister_ui()
    unregister_icons()

if __name__ == "__main__": register()
