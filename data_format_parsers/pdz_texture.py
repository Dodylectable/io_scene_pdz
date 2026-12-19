# ==========================================================================================
#   PERFECT DARK ZERO: TEXTURE ("*.tga.bin" / "default.rba" assets inside a CAFF package)
#
#   The game hands the data to the Xbox 360 header setup with "mips follow the base level" so the layout is the console default: Every level tiled in 32 x 32 block tiles and
#   4 KB aligned, the base level at block 0, 0 of the data, then the mips, with every level whose shorter side is 16 texels or less packed together into one tile.
#   A 2D set repeats that chain depth times with each copy 4 KB aligned. Block compressed data is stored with the bytes of every 16-bit word swapped, 32-bit texels with every 32-bit word reversed.
#
#   The names are the export hashes of the source images ("_0x076F6511.tga.bin"); the rendergraphs that use a texture point at it through their texture table.
# ==========================================================================================

import re, numpy as np

from .pdz_caff import CaffPackage
from ..pdz_common import (TEXTURE_2D, TEXTURE_2D_SET, TEXTURE_FORMATS, FORMAT_MASK, ENDIAN_SHIFT, TILED_BIT, GPU_FORMAT_8_8_8_8, GPU_FORMAT_8, GPU_FORMAT_8_8, GPU_FORMAT_5_6_5, GPU_FORMAT_DXN, TILED_ALIGNMENT, ASSET_TEXTURE, swap_endian, untile, tiled_texture_size)
from ..utilities import asset_stem

class Texture:
    """One texture asset: its header, and the base level of each 2D image it holds, decoded to linear PC-order data."""
    def __init__(self, package: CaffPackage, asset: int):
        self.package: CaffPackage = package
        self.asset: int = asset
        self.name: str = package.asset_names[asset]
        self.stem: str = asset_stem(self.name)
        # "_0x076F6511.tga.bin" -> "_0x076F6511"; a repeated export gets "(1)" after the extension.
        source = re.match(r"(.+?)\.(?:tga|rgb|bmp|png|dds|iff)(?:\.bin)?(?:\((\d+)\))?$", self.name.replace("\\", "/").rsplit("/", 1)[-1], re.I)
        if source: self.stem = source.group(1) + (f"_{source.group(2)}" if source.group(2) else "")
        if self.stem == "default.rba" or self.stem == "default":
            # Particle textures are all "default.rba"; the folder above the version folder names them.
            parts = self.name.replace("\\", "/").split("/")
            self.stem = parts[-3] if len(parts) >= 3 else self.stem
        section = package.data_sections[asset]
        self.d3d_format: int = package.u32(section, 0x18)
        self.gpu_format: int = self.d3d_format & FORMAT_MASK
        self.endian: int = (self.d3d_format >> ENDIAN_SHIFT) & 3
        self.tiled: bool = bool(self.d3d_format & TILED_BIT)
        self.kind: int = package.u32(section, 0x1C)
        self.width: int = package.u16(section, 0x24)
        self.height: int = package.u16(section, 0x26)
        self.levels: int = package.u8(section, 0x2C)
        self.depth: int = package.u32(section, 0x34)
        self.texels: tuple[int, int] | None = package.pointer(section, 0x28)

    @property
    def format_name(self) -> str:
        info = TEXTURE_FORMATS.get(self.gpu_format)
        return info[0] if info else f"0x{self.d3d_format:08X}"

    @property
    def is_2d(self) -> bool:
        """Plain 2D textures and sets of 2D textures; cube, volume and array textures aren't imported."""
        return self.kind in (TEXTURE_2D, TEXTURE_2D_SET) and self.gpu_format in TEXTURE_FORMATS and self.texels is not None

    @property
    def is_normal_map(self) -> bool: return self.gpu_format == GPU_FORMAT_DXN

    @property
    def image_count(self) -> int: return max(1, self.depth) if self.kind == TEXTURE_2D_SET else 1

    def slice_stride(self) -> int:
        """Bytes from one image of a 2D set to the next: its whole mip chain, 4 KB aligned (as the game steps through them at load)."""
        name, block_size, bytes_per_block, dxgi = TEXTURE_FORMATS[self.gpu_format]
        size = tiled_texture_size(self.width, self.height, self.levels, block_size, bytes_per_block)
        return (size + TILED_ALIGNMENT - 1) & ~(TILED_ALIGNMENT - 1)

    def read_image(self, index: int = 0) -> tuple[bytes, int | None]:
        """The base level of image `index` as linear data in PC byte order: (block data, its DXGI format) for block compressed formats,
        or (R, G, B, A bytes per texel, None) for the others."""
        name, block_size, bytes_per_block, dxgi = TEXTURE_FORMATS[self.gpu_format]
        blocks_x = max(1, (self.width + block_size - 1) // block_size)
        blocks_y = max(1, (self.height + block_size - 1) // block_size)
        section = self.package.sections[self.texels[0]]
        start = section.file_offset + self.texels[1] + index * self.slice_stride()
        end = section.file_offset + section.size
        data = np.frombuffer(self.package.reader.data, dtype=np.uint8, count=max(0, end - start), offset=start)
        data = data[:len(data) - len(data) % 4]
        data = swap_endian(data, self.endian)
        if self.tiled: data = untile(data, blocks_x, blocks_y, bytes_per_block)
        else: data = data[:blocks_x * blocks_y * bytes_per_block]
        if dxgi is not None: return data.tobytes(), dxgi
        return expand_to_rgba(data, self.gpu_format).tobytes(), None

# ------------------------------------------------------------------------------------------
# PIXEL FORMATS
# ------------------------------------------------------------------------------------------

def expand_to_rgba(data: np.ndarray, gpu_format: int) -> np.ndarray:
    """Uncompressed texels (already in PC byte order) as R, G, B, A bytes."""
    if gpu_format == GPU_FORMAT_8_8_8_8:
        texels = data.reshape(-1, 4)
        return texels.copy() # stored X, Y, Z, W = R, G, B, A
    if gpu_format == GPU_FORMAT_8:
        luminance = data.reshape(-1, 1)
        return np.concatenate([luminance, luminance, luminance, np.full_like(luminance, 255)], axis=1)
    if gpu_format == GPU_FORMAT_8_8:
        texels = data.reshape(-1, 2) # luminance in the low byte, alpha in the high one
        return np.concatenate([texels[:, :1], texels[:, :1], texels[:, :1], texels[:, 1:]], axis=1)
    if gpu_format == GPU_FORMAT_5_6_5:
        value = data.reshape(-1, 2)[:, 0].astype(np.uint16) | (data.reshape(-1, 2)[:, 1].astype(np.uint16) << 8)
        r = ((value >> 11) & 31) * 255 // 31
        g = ((value >> 5) & 63) * 255 // 63
        b = (value & 31) * 255 // 31
        return np.stack([r, g, b, np.full_like(r, 255)], axis=1).astype(np.uint8)
    raise ValueError(f"No decoder for GPU format 0x{gpu_format:02X}")

def read_textures(package: CaffPackage) -> dict[int, Texture]:
    """Every texture asset of the package by asset index."""
    return {asset: Texture(package, asset) for asset in package.assets_of_type(ASSET_TEXTURE)}
