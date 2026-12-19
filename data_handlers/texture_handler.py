# ==========================================================================================
#   TEXTURE HANDLER
#       2D textures of a package as Blender images. Each base level is written as a DDS (block
#       compressed formats as they are, the others expanded to RGBA8), loaded by Blender, packed
#       into the .blend and the temporary file deleted, so nothing is written beside the game.
#       Cube, volume and array textures are skipped. An image made earlier with the same name,
#       format, size and texels is reused, from any package and any folder (models share copies of
#       the same texture). The hash names aren't unique (different textures in different folders
#       can share one), so a different texture whose name is taken gets its folder added to it.
# ==========================================================================================

import bpy, os, tempfile, zlib

from ..io import Writer
from ..pdz_common import DXGI_R8G8B8A8_UNORM
from ..data_format_parsers.pdz_caff import CaffPackage
from ..data_format_parsers.pdz_texture import Texture, read_textures

# ------------------------------------------------------------------------------------------
# DDS
# ------------------------------------------------------------------------------------------

def dds_file(width: int, height: int, data: bytes, dxgi: int) -> bytes:
    """One level as a DDS with a DX10 header (block formats need whole 4 x 4 blocks, so their size is rounded up to 4)."""
    writer = Writer(bytearray())
    writer.ascii_string("DDS ")
    writer.uint32(124)                   # Header size
    writer.uint32(0x1007)                # CAPS | HEIGHT | WIDTH | PIXELFORMAT
    writer.uint32(height)
    writer.uint32(width)
    writer.write("4I", 0, 0, 1, 0)       # Pitch, depth, mip count, first reserved
    writer.write("10I", *([0] * 10))     # Rest of reserved1
    writer.uint32(32)                    # Pixel format size
    writer.uint32(4)                     # FOURCC
    writer.ascii_string("DX10")
    writer.write("5I", *([0] * 5))
    writer.uint32(0x1000)                # TEXTURE
    writer.write("4I", *([0] * 4))
    writer.write("5I", dxgi, 3, 0, 1, 0) # DXGI format, TEXTURE2D, misc, array size, misc2
    writer.write_bytes(data)
    return bytes(writer.file)

# ------------------------------------------------------------------------------------------
# IMAGES
# ------------------------------------------------------------------------------------------

def image_name(texture: Texture, index: int) -> str:
    """The texture's hash name ("_0x076F6511", "_0x076F6511_2" for image 2 of a set); when another texture already has it, its folder
    is added ("_0x06ACBF01_johnathan_hands")."""
    name = texture.stem if texture.image_count == 1 else f"{texture.stem}_{index}"
    if bpy.data.images.get(name) is None: return name
    folders = texture.name.replace("\\", "/").split("/")
    return f"{name}_{folders[-2]}" if len(folders) >= 2 else name

def texel_checksum(data: bytes) -> str: return f"{zlib.crc32(data):08X}"

def existing_images() -> dict[tuple, bpy.types.Image]:
    """The images this add-on made earlier, by hash name, format, size and texel checksum."""
    return {(image.pdz.texture_name, image.pdz.format, image.pdz.width, image.pdz.height, image.pdz.checksum): image
            for image in bpy.data.images if image.pdz.asset_name and image.pdz.checksum}

def build_image(texture: Texture, index: int, data: bytes, dxgi: int | None, package_name: str, temp_dir: str) -> bpy.types.Image:
    if dxgi is None: width, height, dxgi = texture.width, texture.height, DXGI_R8G8B8A8_UNORM
    else: width, height = max(4, (texture.width + 3) & ~3), max(4, (texture.height + 3) & ~3)
    name = image_name(texture, index)
    path = os.path.join(temp_dir, f"{name}.dds")
    with open(path, "wb") as dds: dds.write(dds_file(width, height, data, dxgi))
    try:
        image = bpy.data.images.load(path)
        image.pack()
    finally:
        try: os.remove(path)
        except OSError: pass
    image.name = name
    image.alpha_mode = 'CHANNEL_PACKED'
    if texture.is_normal_map: image.colorspace_settings.name = "Non-Color"

    props = image.pdz
    props.package, props.asset_name, props.asset_index = package_name, texture.name, texture.asset
    props.format, props.kind, props.width, props.height = texture.format_name, texture.kind, texture.width, texture.height
    props.levels, props.image_index = texture.levels, index
    props.texture_name, props.checksum = texture.stem, texel_checksum(data)
    return image

class TextureLibrary:
    """The images of one package's textures, built the first time something asks for them."""
    def __init__(self, package: CaffPackage, package_name: str):
        self.package: CaffPackage = package
        self.package_name: str = package_name
        self.textures: dict[int, Texture] = read_textures(package)
        self.images: dict[tuple[int, int], bpy.types.Image | None] = {}
        self.temp_dir: str | None = None
        self.built = 0
        self.existing: dict[tuple, bpy.types.Image] = existing_images()

    def image(self, asset: int | None, index: int = 0) -> bpy.types.Image | None:
        """The image of a texture asset (None for a texture that isn't 2D or can't be decoded)."""
        if asset is None: return None
        key = (asset, index)
        if key in self.images: return self.images[key]
        texture = self.textures.get(asset)
        image = None
        if texture is not None and texture.is_2d and index < texture.image_count:
            try:
                data, dxgi = texture.read_image(index)
                content = (texture.stem, texture.format_name, texture.width, texture.height, texel_checksum(data))
                image = self.existing.get(content)
                if image is None:
                    if self.temp_dir is None: self.temp_dir = tempfile.mkdtemp(prefix="pdz_textures_")
                    image = build_image(texture, index, data, dxgi, self.package_name, self.temp_dir)
                    self.existing[content] = image
                    self.built += 1
            except Exception as error:
                print(f"[TEX] {texture.stem}: {error}")
                image = None
        elif texture is not None: print(f"[TEX] {texture.stem}: {texture.format_name} kind {texture.kind} skipped (only 2D textures are imported)")
        self.images[key] = image
        return image

    def close(self) -> None:
        if self.temp_dir is not None:
            try: os.rmdir(self.temp_dir)
            except OSError: pass
