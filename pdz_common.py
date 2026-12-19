# ==========================================================================================
#   PERFECT DARK ZERO ENGINE DATA
#       Constants of the game's package and scene formats that only this add-on needs:
#       Xbox 360 vertex declaration codes, primitive types, scene node names, texture
#       formats, and the Xbox 360 texture memory layout (tiling, byte order).
# ==========================================================================================

import numpy as np

GAME_PDZ = "Perfect Dark Zero"

# ------------------------------------------------------------------------------------------
# PACKAGES
# ------------------------------------------------------------------------------------------

CAFF_MAGIC = b"CAFF"

POOL_DATA, POOL_GPU, POOL_STREAM = 0, 1, 2
"""0-based pool of a section: structures (relocated), GPU data (vertices, indices, texels), precompiled command data."""

ASSET_RENDERGRAPH = "rendergraph"
"""A model or level: a scene graph of nodes (see the rendergraph parser)."""

ASSET_TEXTURE = "texture"

# ------------------------------------------------------------------------------------------
# SCENE NODES
# ------------------------------------------------------------------------------------------

NODE_CHILD, NODE_SIBLING, NODE_PARENT = 0x14, 0x18, 0x1C
"""Pointer fields of every node header: first child, next sibling, parent."""

ND_SKELETON       = "ndSkeleton"
ND_MTX_ARRAY      = "ndMtxArray"
ND_RIGID_SKIN_IDX = "ndRigidSkinIdx"
ND_VERTEX_BUFFER  = "ndVertexBuffer2"
ND_PUSH_BUFFER    = "ndPushBuffer"
ND_SHADER         = "ndShader2"
ND_SHADER_PARAM   = "ndShaderParam2"

SHADER_PASS_FULL, SHADER_PASS_NORMALS, SHADER_PASS_COLOR = 0, 6, 7
"""Render passes a material's samplers are listed for (nine in all; the others aren't identified): the full shading pass, the pass that
binds only the normal map (next to engine buffers), and the pass that binds only the surface color."""

# ------------------------------------------------------------------------------------------
# XBOX 360 VERTEX DECLARATIONS (D3DVERTEXELEMENT9)
# ------------------------------------------------------------------------------------------

DECL_FLOAT1, DECL_FLOAT2, DECL_FLOAT3, DECL_FLOAT4 = 0x2C23A4, 0x2C23A5, 0x2A23B9, 0x1A23A6
DECL_SHORT2, DECL_SHORT4 = 0x2C2359, 0x1A235A
DECL_DEC3N, DECL_UBYTE4N, DECL_D3DCOLOR = 0x2A2187, 0x1A2086, 0x182886

DECL_END_STREAM = 0xFF
"""Stream number of the element that ends a declaration."""

USAGE_POSITION, USAGE_BLENDWEIGHT, USAGE_BLENDINDICES, USAGE_NORMAL = 0, 1, 2, 3
USAGE_TEXCOORD, USAGE_TANGENT, USAGE_BINORMAL, USAGE_COLOR = 5, 6, 7, 10

BONE_INDEX_STRIDE = 3
"""Blend indices count constant registers: three per bone matrix, so index / 3 is the bone slot."""

# ------------------------------------------------------------------------------------------
# PRIMITIVES
# ------------------------------------------------------------------------------------------

PRIM_TRIANGLE_LIST, PRIM_TRIANGLE_FAN, PRIM_TRIANGLE_STRIP, PRIM_QUAD_LIST = 4, 5, 6, 13

# ------------------------------------------------------------------------------------------
# SPACE
# ------------------------------------------------------------------------------------------

GAME_UNITS_TO_METERS = 0.01
"""Models are authored in centimeters (A character's skeleton stands about 185 units tall)."""

# ------------------------------------------------------------------------------------------
# TEXTURES
# ------------------------------------------------------------------------------------------

TEXTURE_2D, TEXTURE_CUBE, TEXTURE_VOLUME, TEXTURE_2D_SET, TEXTURE_ARRAY = 0, 2, 3, 4, 5
"""Texture kinds (header +0x1C). A 2D set is `depth` separate 2D textures stored one after another (each 4 KB aligned); the game
binds the first unless a shader instance picks another."""

TEXTURE_INDEX_DYNAMIC = 0x10000
"""A sampler texture index at or above this isn't in the rendergraph's texture table: The engine binds a buffer of its own there (shadow map, light buffer, reflection, etc.)."""

# Xbox 360 D3DFORMAT fields: Bits 0-5 GPU texture format, 6-7 byte order, 8 tiled.
FORMAT_MASK, ENDIAN_SHIFT, TILED_BIT = 0x3F, 6, 0x100
ENDIAN_NONE, ENDIAN_8IN16, ENDIAN_8IN32, ENDIAN_16IN32 = 0, 1, 2, 3

GPU_FORMAT_8, GPU_FORMAT_5_6_5, GPU_FORMAT_8_8_8_8, GPU_FORMAT_8_8 = 0x02, 0x04, 0x06, 0x0A
GPU_FORMAT_DXT1, GPU_FORMAT_DXT2_3, GPU_FORMAT_DXT4_5, GPU_FORMAT_DXN = 0x12, 0x13, 0x14, 0x31

TEXTURE_FORMATS = {
    # GPU format: (Name, texels per block side, bytes per block, DXGI format of the block data or None = expanded to RGBA8)
    GPU_FORMAT_DXT1:    ("DXT1", 4, 8, 71),  # BC1_UNORM
    GPU_FORMAT_DXT2_3:  ("DXT3", 4, 16, 74), # BC2_UNORM
    GPU_FORMAT_DXT4_5:  ("DXT5", 4, 16, 77), # BC3_UNORM
    GPU_FORMAT_DXN:     ("DXN", 4, 16, 83),  # BC5_UNORM
    GPU_FORMAT_8_8_8_8: ("A8B8G8R8", 1, 4, None),
    GPU_FORMAT_8:       ("L8", 1, 1, None),
    GPU_FORMAT_8_8:     ("A8L8", 1, 2, None),
    GPU_FORMAT_5_6_5:   ("R5G6B5", 1, 2, None),
}

DXGI_R8G8B8A8_UNORM = 28

TILE_BLOCKS = 32
"""Tiled surfaces are laid out in 32 x 32 block tiles so their pitch and height are padded to 32 blocks."""

TILED_ALIGNMENT = 4096
"""Each mip level (and each slice of a 2D set) starts on a 4KB boundary."""

PACKED_MIP_SIZE = 16
"""Levels whose shorter side is 16 texels or less share one tile (the packed mip tail)."""

def swap_endian(data: np.ndarray, endian: int) -> np.ndarray:
    """Undo the GPU byte order of a texture: 8in16 swaps the bytes of every 16-bit word, 8in32 reverses every 32-bit word, 16in32 swaps the 16-bit halves of every 32-bit word. Block compressed data is 8in16."""
    if endian == ENDIAN_8IN16:  return data.reshape(-1, 2)[:, ::-1].reshape(-1)
    if endian == ENDIAN_8IN32:  return data.reshape(-1, 4)[:, ::-1].reshape(-1)
    if endian == ENDIAN_16IN32: return data.reshape(-1, 2, 2)[:, ::-1, :].reshape(-1)
    return data

def tiled_coordinates(offsets: np.ndarray, width: int, bytes_per_block: int) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) block coordinates of the blocks at these sequential positions in a tiled surface width blocks wide (The Xbox 360's 2D tiling: 32x32 block macro tiles interleaved inside by a pattern that depends on the block size)."""
    aligned_width = (width + 31) & ~31
    log_bpp = (bytes_per_block >> 2) + ((bytes_per_block >> 1) >> (bytes_per_block >> 2))
    byte_offset = offsets << log_bpp
    tiled = ((byte_offset & ~4095) >> 3) + ((byte_offset & 1792) >> 2) + (byte_offset & 63)
    macro = tiled >> (7 + log_bpp)

    macro_x = (macro % (aligned_width >> 5)) << 2
    tile_x = (((tiled >> (5 + log_bpp)) & 2) + (byte_offset >> 6)) & 3
    micro_x = ((((tiled >> 1) & ~15) + (tiled & 15)) & ((bytes_per_block << 3) - 1)) >> log_bpp
    x = ((macro_x + tile_x) << 3) + micro_x

    macro_y = (macro // (aligned_width >> 5)) << 2
    tile_y = ((tiled >> (6 + log_bpp)) & 1) + (((byte_offset & 2048) >> 10) & 2)
    micro_y = (((tiled & (((bytes_per_block << 6) - 1) & ~31)) + ((tiled & 15) << 1)) >> (3 + log_bpp)) & ~1
    y = ((macro_y + tile_y) << 3) + micro_y + ((tiled & 16) >> 4)
    return x, y

def untile(data: np.ndarray, width: int, height: int, bytes_per_block: int) -> np.ndarray:
    """A tiled level (`width` x `height` blocks, starting at block 0, 0 of its tiles) as linear rows of blocks."""
    aligned_width, aligned_height = (width + 31) & ~31, (height + 31) & ~31
    count = min(aligned_width * aligned_height, len(data) // bytes_per_block)
    offsets = np.arange(count, dtype=np.int64)
    x, y = tiled_coordinates(offsets, width, bytes_per_block)
    blocks = data[:count * bytes_per_block].reshape(count, bytes_per_block)
    inside = (x < width) & (y < height)
    linear = np.zeros((height, width, bytes_per_block), dtype=np.uint8)
    linear[y[inside], x[inside]] = blocks[inside]
    return linear.reshape(-1)

def tiled_level_size(width: int, height: int, block_size: int, bytes_per_block: int) -> int:
    """Bytes one tiled level takes: its blocks padded to whole tiles, then to 4 KB."""
    blocks_x = (max(1, (width + block_size - 1) // block_size) + TILE_BLOCKS - 1) & ~(TILE_BLOCKS - 1)
    blocks_y = (max(1, (height + block_size - 1) // block_size) + TILE_BLOCKS - 1) & ~(TILE_BLOCKS - 1)
    return (blocks_x * blocks_y * bytes_per_block + TILED_ALIGNMENT - 1) & ~(TILED_ALIGNMENT - 1)

def tiled_texture_size(width: int, height: int, levels: int, block_size: int, bytes_per_block: int) -> int:
    """Bytes a whole tiled mip chain takes (base level, then the mips at the next 4 KB boundary; every level from the first one whose
    shorter side is 16 texels or less shares one tile)."""
    total = 0
    for level in range(max(1, levels)):
        w, h = max(1, width >> level), max(1, height >> level)
        total += tiled_level_size(w, h, block_size, bytes_per_block)
        if min(w, h) <= PACKED_MIP_SIZE: break
    return total
