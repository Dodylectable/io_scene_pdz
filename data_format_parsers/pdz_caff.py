# ==========================================================================================
#   PERFECT DARK ZERO: CAFF PACKAGE (.pkg)
#       pdz\ASSETS\PackageData\<id>.pkg. Shipping packages are one zlib stream; The inflated file starts with "CAFF".
#
#   A section is one asset's slice of one pool. At load the game adds the destination section's
#   address to every relocated u32, so a stored pointer is an offset into its destination
#   section and a slot without a relocation is a null pointereader. An asset's type is the name at
#   the start of its .data section ("rendergraph", "texture", etc.).
# ==========================================================================================

from ..io import Reader, read_package_bytes
from ..pdz_common import CAFF_MAGIC, POOL_DATA

class CaffSection:
    """One asset's slice of one pool."""
    def __init__(self, asset: int, start: int, size: int, pool: int, alignment: int, file_offset: int):
        self.asset: int = asset
        """0-based asset index."""
        self.start: int = start
        """Offset inside its pool."""
        self.size: int = size
        self.pool: int = pool
        """0-based pool: 0 .data, 1 .gpu, 2 .stream."""
        self.alignment: int = alignment
        self.file_offset: int = file_offset
        """Where the section starts in the (inflated) file."""

class CaffPackage:
    """A whole package: assets, their sections and the relocation table that turns stored offsets into pointers."""
    def __init__(self, data: bytes):
        self.reader: Reader = Reader(data, False)
        reader = self.reader

        if reader.read_raw(4) != CAFF_MAGIC: raise ValueError("Not a CAFF package")
        self.version: str = reader.read_fixed_string(16)
        self.header_hash: int = reader.uint32()
        (self.asset_count, self.section_count, self.byteswap_group_count, self.byteswap_count, self.relocation_group_count, self.relocation_count, self.extra_count) = reader.read("7I")
        self.data_size: int = reader.uint32()
        self.header_size: int = reader.uint32()
        self.flags: int = reader.ubyte()
        self.pool_count: int = reader.ubyte()

        # Pools sit back to back after the header; The table only gives their sizes.
        self.pool_names: list[str] = []
        self.pool_offsets: list[int] = []
        cursor = self.header_size
        for pool in range(self.pool_count):
            reader.seek(0x40 + 40 * pool)
            self.pool_names.append(reader.read_fixed_string(8))
            reader.skip(8)
            size = reader.uint32()
            self.pool_offsets.append(cursor)
            cursor += size

        # Tables
        reader.seek(self.header_size + self.data_size)
        name_buffer_size = reader.uint32()
        name_offsets = [reader.uint32() for _ in range(self.asset_count)]
        names_start = reader.tell()
        self.asset_names: list[str] = [reader.c_string_at(names_start + offset) for offset in name_offsets]
        reader.seek(names_start + name_buffer_size)

        self.sections: list[CaffSection] = []
        for _ in range(self.section_count):
            asset, start, size = reader.read("3I")
            pool, alignment = reader.ubyte() - 1, reader.ubyte()
            file_offset = self.pool_offsets[pool] + start if 0 <= pool < self.pool_count else -1
            self.sections.append(CaffSection(asset - 1, start, size, pool, alignment, file_offset))

        reader.skip(12 * self.byteswap_group_count + 4 * self.byteswap_count)
        groups = reader.read_array("3I", self.relocation_group_count)
        offsets = reader.read_array("I", self.relocation_count)

        self.pointer_maps: dict[int, dict[int, int]] = {}
        """{source section: {offset in it: destination section}} (0-based sections)."""
        k = 0
        for source, destination, count in groups:
            slots = self.pointer_maps.setdefault(source - 1, {})
            for (offset,) in offsets[k:k + count]: slots[offset] = destination - 1
            k += count

        self.data_sections: dict[int, int] = {}
        """Asset -> its .data section."""
        for index, section in enumerate(self.sections):
            if section.pool == POOL_DATA and section.asset not in self.data_sections: self.data_sections[section.asset] = index

    @classmethod
    def from_file(cls, path: str) -> "CaffPackage": return cls(read_package_bytes(path))

    # ------------------------------------------------------------------------------------------
    # LOOKUPS
    # ------------------------------------------------------------------------------------------

    def asset_type(self, asset: int) -> str:
        """The type name at the start of the asset's .data section ("" when it has none)."""
        section = self.data_sections.get(asset)
        if section is None: return ""
        return self.reader.c_string_at(self.sections[section].file_offset)[:32]

    def assets_of_type(self, type_name: str) -> list[int]:
        return [asset for asset in range(self.asset_count) if self.asset_type(asset) == type_name]

    def pointer(self, section: int, offset: int) -> tuple[int, int] | None:
        """(destination section, offset in it) of the pointer stored at `section` + `offset`, or None for a null pointereader."""
        destination = self.pointer_maps.get(section, {}).get(offset)
        if destination is None: return None
        return (destination, self.u32(section, offset))

    def at(self, section: int, offset: int) -> Reader:
        """The package reader positioned at `section` + `offset`."""
        return self.reader.seek(self.sections[section].file_offset + offset)

    def u8(self, section: int, offset: int)  -> int:   return self.at(section, offset).ubyte()
    def u16(self, section: int, offset: int) -> int:   return self.at(section, offset).ushort()
    def u32(self, section: int, offset: int) -> int:   return self.at(section, offset).uint32()
    def f32(self, section: int, offset: int) -> float: return self.at(section, offset).float32()

    def string(self, pointer: tuple[int, int] | None) -> str:
        """The null-terminated string a pointer points at ("" for null)."""
        if pointer is None: return ""
        return self.reader.c_string_at(self.sections[pointer[0]].file_offset + pointer[1])
