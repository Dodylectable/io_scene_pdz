# ==========================================================================================
#   I/O HELPER LAYER
#       Reading and writing binary data from and into files.
#
#       Deliberately free of Blender imports: every format parser sits on top of this, so
#       keeping it plain Python means the binary layer can be exercised on its own.
# ==========================================================================================

import os, struct, zlib, numpy as np

ReadError = struct.error
"""What a read past the end of the buffer (or a bad format) raises; catch this instead of importing struct."""

# =============
# READER CLASS
# =============

class Reader(object):
    """Data parser class. Used for reading binary data from a file!"""
    def __init__(self, buf: bytes, is_little_endian: bool = True):
        """Construct the Reader object. Input data and if we want to use Little Endian for our reading process. (Default is BE)"""
        super().__init__()

        # ==============
        # CLASS MEMBERS
        # ==============

        self.offset: int = 0
        """The offset or position we are currently at in reading the file."""

        self.data: bytes = buf
        """The bytes that the current instance of Reader is currently pulling from."""

        self.LE: bool = is_little_endian
        """Is this file being read in Little Endian?"""

        self.length: int = len(buf)
        """Total number of bytes in the data buffer provided."""

    # =============
    # CORE METHODS
    # =============

    def tell(self) -> int:
        """Where are we in our data buffer? Returns the offset."""
        return self.offset
    
    def skip(self, skip_by: int):
        """Move the offset forward by the given number of bytes."""
        self.offset += skip_by

    def seek(self, position: int) -> "Reader":
        """Manually set the read position offset at the given position. Returns the Reader, so a jump and a read chain: `reader.seek(offset).uint32()`."""
        self.offset = position
        return self

    def remaining(self) -> int:
        """How many bytes are left after the current position."""
        return self.length - self.offset

    def align(self, alignment: int = 4) -> "Reader":
        """Move the position up to the next multiple of `alignment` (the reading side of Writer.align)."""
        self.offset = (self.offset + alignment - 1) // alignment * alignment
        return self

    def read(self, fmt) -> tuple:
        """Using `struct.unpack_from()`, return the needed value and advance the position forward by the number of bytes the desired type occupies.
        The byte order is always explicit ("<" / ">"), so mixed formats like "hI" are read with no alignment padding."""
        fmt = ("<" if self.LE else ">") + fmt
        result = struct.unpack_from(fmt, self.data, self.offset)
        self.offset += struct.calcsize(fmt)
        return result

    def read_array(self, fmt, count: int) -> list[tuple]:
        """Read `count` consecutive records of the same layout (a vertex list, a face list...) in one go and return them as a list of
        tuples. Much faster than a Python loop of single reads for big arrays."""
        if count <= 0: return []
        fmt = ("<" if self.LE else ">") + fmt
        size = struct.calcsize(fmt)
        end = self.offset + size * count
        if end > self.length: raise struct.error(f"read_array: {count} records of {size} bytes at {self.offset} run past the end ({self.length})")
        records = list(struct.iter_unpack(fmt, self.data[self.offset:end]))
        self.offset = end
        return records

    def read_numpy(self, dtype, count: int):
        """Read `count` records straight into a numpy array of `dtype` (a view of the buffer, no copy) and advance past them."""
        array = np.frombuffer(self.data, dtype, count, self.offset)
        self.offset += array.nbytes
        return array
    
    def read_string(self, length: int, encoding: str = 'utf-8', errors: str = 'replace') -> str:
        """Credit: arcusmaximus, Modified by Dodylectable | Read a string from `x` amount of bytes."""
        if length <= 0: return ""
            
        result = self.read_bytes(length)

        if hasattr(result, 'tobytes'): raw_bytes = result.tobytes()
        else: raw_bytes = result
            
        return raw_bytes.decode(encoding, errors=errors)
    
    def read_null_terminated_string(self, encoding: str = 'utf-8', errors: str = 'replace') -> str:
        """Read a series of bytes until we're met with a null byte then return that as a string."""
        data = self.data if isinstance(self.data, (bytes, bytearray)) else bytes(self.data)
        end = data.find(b'\x00', self.offset)
        if end < 0: end = self.length
        result = bytes(data[self.offset:end]).decode(encoding, errors=errors)
        self.offset = min(end + 1, self.length)
        return result

    def read_fixed_string(self, length: int, encoding: str = 'latin-1', errors: str = 'replace') -> str:
        """Read a fixed-width, null-padded string field: `length` bytes are consumed, the text stops at the first null byte."""
        return bytes(self.read_bytes(length)).split(b'\x00', 1)[0].decode(encoding, errors=errors)
    
    def read_prefixed_string_int(self, encoding: str = 'utf-8', errors: str = 'replace') -> str:
        """Read string length (based on an unsigned integer value) then read the actual string per said length."""
        length = self.uint32()
        return self.read_string(length, encoding, errors)

    def read_prefixed_string_short(self, encoding: str = 'utf-8', errors: str = 'replace') -> str:
        """Read string length (based on an unsigned short value) then read the actual string per said length."""
        length = self.ushort()
        return self.read_string(length, encoding, errors)
    
    def read_bytes(self, length: int) -> memoryview:
        """Credit: arcusmaximus | Read a series of `x` bytes."""
        result = self.read_bytes_at(0, length)
        self.offset += length
        return result

    def read_raw(self, length: int) -> bytes:
        """Read a series of `x` bytes as an owned `bytes` copy (outlives the buffer, hashable, works with bytes methods)."""
        return bytes(self.read_bytes(length))

    def read_bytes_at(self, offset: int, length: int) -> memoryview:
        """Credit: arcusmaximus | Read raw bytes from the given offset for the given number of bytes forward."""
        return memoryview(self.data)[self.offset + offset:self.offset + offset + length]

    def read_bit_stream(self, length: int) -> int:
        """Read `length` bytes as one unsigned integer in the reader's byte order: a packed bit stream whose bit n is `(value >> n) & 1`
        (little-endian streams read LSB first, the way 32-bit words are shifted out)."""
        return int.from_bytes(self.read_bytes(length), "little" if self.LE else "big")

    # ===================================================================================================================================================================

    # ===========
    # DATA TYPES 
    # ===========

    # ======
    # BYTES
    # ======
        
    def byte(self) -> int:
        """Read a signed 8-bit integer and advance the position forward by 1 byte."""
        return self.read("b")[0]

    def ubyte(self) -> int:
        """Read an unsigned 8-bit integer and advance the position forward by 1 byte."""
        return self.read("B")[0]
    
    # =======
    # SHORTS
    # =======

    def short(self) -> int:
        """Read a signed 16-bit integer and advance the position forward by 2 bytes."""
        return self.read("h")[0]

    def ushort(self) -> int:
        """Read an unsigned 16-bit integer and advance the position forward by 2 bytes."""
        return self.read("H")[0]
    
    # =========
    # INTEGERS
    # =========

    def int24(self) -> int:
        """Read a signed 24-bit integer and advance the position forward by 3 bytes."""
        b = self.read_bytes(3)
        val = int.from_bytes(b, byteorder='little' if self.LE else 'big', signed=False)
        # Sign extend if the 24th bit (0x800000) is set
        if val & 0x800000: val -= 0x1000000
        return val

    def uint24(self) -> int:
        """Read an unsigned 24-bit integer and advance the position forward by 3 bytes."""
        b = self.read_bytes(3)
        return int.from_bytes(b, byteorder='little' if self.LE else 'big', signed=False)

    def int32(self) -> int:
        """Read a signed 32-bit integer and advance the position forward by 4 bytes."""
        return self.read("i")[0]

    def uint32(self) -> int:
        """Read an unsigned 32-bit integer and advance the position forward by 4 bytes."""
        return self.read("I")[0]

    def int48(self) -> int:
        """Read a signed 48-bit integer and advance the position forward by 6 bytes."""
        b = self.read_bytes(6)
        val = int.from_bytes(b, byteorder='little' if self.LE else 'big', signed=False)
        # Sign extend if the 48th bit (0x800000000000) is set
        if val & 0x800000000000: val -= 0x1000000000000
        return val

    def uint48(self) -> int:
        """Read an unsigned 48-bit integer and advance the position forward by 6 bytes."""
        b = self.read_bytes(6)
        return int.from_bytes(b, byteorder='little' if self.LE else 'big', signed=False)

    def int64(self) -> int:
        """Read a signed 64-bit integer and advance the position forward by 8 bytes."""
        return self.read("q")[0]

    def uint64(self) -> int:
        """Read an unsigned 64-bit integer and advance the position forward by 8 bytes."""
        return self.read("Q")[0]
    
    # =======
    # FLOATS
    # =======

    def hfloat16(self) -> float:
        """Read a signed 16-bit half-precision floating point value and advance the position forward by 2 bytes."""
        return self.read("e")[0]

    def bfloat16(self) -> float:
        """Read a 16-bit brain float (the top half of a float32) and advance the position forward by 2 bytes."""
        return bfloat16_from_bits(self.ushort())

    def float32(self) -> float:
        """Read a signed 32-bit floating point value and advance the position forward by 4 bytes."""
        return self.read("f")[0]
        
    # ===================================================================================================================================================================

    # ========
    # VECTORS
    # ========

    # ======
    # BYTES
    # ======

    def vec3sb(self) -> tuple[int, int, int]:
        """Read three signed 8-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 3 bytes."""
        return self.read("3b")
    
    def vec3ub(self) -> tuple[int, int, int]:
        """Read three unsigned 8-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 3 bytes."""
        return self.read("3B")
    
    def vec4sb(self) -> tuple[int, int, int, int]:
        """Read four signed 8-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 4 bytes."""
        return self.read("4b")
    
    def vec4ub(self) -> tuple[int, int, int, int]:
        """Read four unsigned 8-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 4 bytes."""
        return self.read("4B")
    
    # =======
    # SHORTS
    # =======
    
    def vec2ss(self) -> tuple[int, int]:
        """Read two signed 16-bit numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.read("2h")
    
    def vec2us(self) -> tuple[int, int]:
        """Read two unsigned 16-bit numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.read("2H")
        
    def vec3ss(self) -> tuple[int, int, int]:
        """Read three signed 16-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.read("3h")
    
    def vec3us(self) -> tuple[int, int, int]:
        """Read three unsigned 16-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.read("3H")

    def vec4ss(self) -> tuple[int, int, int, int]:
        """Read four signed 16-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("4h")

    def vec4us(self) -> tuple[int, int, int, int]:
        """Read four unsigned 16-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("4H")
    
    # =========
    # INTEGERS
    # =========
    
    def vec2si(self) -> tuple[int, int]:
        """Read two 32-bit signed integers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("2i")
    
    def vec2ui(self) -> tuple[int, int]:
        """Read two 32-bit unsigned integers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("2I")
    
    def vec3si(self) -> tuple[int, int, int]:
        """Read three 32-bit signed integers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.read("3i")
    
    def vec3ui(self) -> tuple[int, int, int]:
        """Read three 32-bit unsigned integers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.read("3I")

    def vec4si(self) -> tuple[int, int, int, int]:
        """Read four 32-bit signed integers as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.read("4i")

    def vec4ui(self) -> tuple[int, int, int, int]:
        """Read four 32-bit unsigned integers as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.read("4I")
    
    # ============
    # HALF-FLOATS
    # ============

    def vec2hf(self) -> tuple[float, float]:
        """Read two 16-bit half-precision floating point numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.read("2e")

    def vec3hf(self) -> tuple[float, float, float]:
        """Read three 16-bit half-precision floating point numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.read("3e")
    
    def vec4hf(self) -> tuple[float, float, float]:
        """Read four 16-bit half-precision floating point numbers and return them as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("4e")
    
    # =======
    # FLOATS
    # =======

    def vec2f(self) -> tuple[float, float]:
        """Read two 32-bit floating point numbers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.read("2f")
    
    def vec3f(self) -> tuple[float, float, float]:
        """Read three 32-bit floating point numbers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.read("3f")
    
    def vec4f(self) -> tuple[float, float, float, float]:
        """Read four 32-bit floating point numbers and return them as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.read("4f")

    # ===================================================================================================================================================================

    # ======================
    # GAME SPECIFIC METHODS
    # ======================

    def dec3n(self) -> tuple[float, float, float]:
        """Perfect Dark Zero: Read a Xenon DEC3N (three signed 10-bit lanes in one dword, x in the LOW bits) as floats in -1..1. Advances by 4 bytes."""
        value = self.uint32()
        out = []
        for lane in range(3):
            component = (value >> (10 * lane)) & 0x3FF
            if component & 0x200: component -= 0x400
            out.append(max(component / 511.0, -1.0))
        return (out[0], out[1], out[2])

    def ubyte4_lanes(self) -> tuple[int, int, int, int]:
        """Perfect Dark Zero: Read a Xenon UBYTE4 / UBYTE4N as its (x, y, z, w) lanes. The lanes are packed into one dword with x in the LOW byte,
        so in a big-endian file x is the LAST byte. Advances by 4 bytes."""
        value = self.uint32()
        return (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF, value >> 24)

    def c_string_at(self, offset: int) -> str:
        """Read the null-terminated latin-1 string at `offset` without moving the read position."""
        end = self.data.find(b'\x00', offset)
        if end < 0: end = self.length
        return bytes(self.data[offset:end]).decode("latin-1", errors="replace")

# ===================================================================================================================================================================

# =============
# WRITER CLASS
# =============

class Writer(object):
    """Data writer class. Used for writing binary data to a file!"""
    def __init__(self, output_file: str | bytearray | None, is_little_endian: bool = True) -> None:
        """Construct the Writer object. Output data and if we want to use Little Endian for our writing process. (Default is BE)"""
        super().__init__()

        # ==============
        # CLASS MEMBERS
        # ==============

        self.offset: int = 0
        """Current position in writing data."""

        self.file = bytearray([]) if output_file is None else output_file
        """The contents of the written file or the written file's location."""

        self.length: int = 0
        """Length of the current buffer."""

        self.is_LE: bool = is_little_endian
        """Is this file Little Endian?"""

        self.raw = isinstance(self.file, bytearray) or self.file is None
        """Are we writing to a raw array of bytes?"""

    # =============
    # CORE METHODS
    # =============

    def close(self):
        """Closes the file."""
        if self.file and not isinstance(self.file, bytearray):
            self.file.close()
            self.file = None

    def save(self, file_path: str) -> None:
        """Save an in-memory buffer to a file. Only meaningful when writing to a bytearray."""
        if not self.raw:
            print("Writer.save() only applies to in-memory buffers; this Writer owns a file handle already.")
            return

        if not self.file: return

        # Create the folder if the caller pointed somewhere that doesn't exist yet.
        folder_dir = os.path.dirname(file_path)
        if folder_dir and not os.path.exists(folder_dir): os.makedirs(folder_dir)

        with open(file_path, "wb") as bin_file: bin_file.write(self.file)

    def write(self, fmt, *args):
        """Pack a value with a format string and write it at the current position."""
        return self.write_bytes(struct.pack(("<" if self.is_LE else ">") + fmt, *args))

    def write_at(self, position: int, fmt, *args):
        """Patch a value at `position` (a size or an offset only known later) and come back to where we were."""
        here = self.tell()
        self.seek(position)
        result = self.write(fmt, *args)
        self.seek(here)
        return result

    def write_bytes(self, data) -> bytes:
        """Write raw bytes at the current position, in either mode.

        For an in-memory buffer this overwrites when the cursor has been seeked backwards (The old version always appended so a seek-then-write silently corrupted the buffer by tacking the patch onto the end).
        Writes past the end grow the buffer zero-filling any gap which is what a file handle does too."""
        data = bytes(data)

        if self.raw:
            end = self.offset + len(data)
            if self.offset == len(self.file): self.file.extend(data)
            else:
                if end > len(self.file): self.file.extend(b"\x00" * (end - len(self.file)))
                self.file[self.offset:end] = data
        else: self.file.write(data)

        self.offset += len(data)
        self.length = len(self.file) if self.raw else max(self.length, self.offset)
        return data

    def align(self, alignment: int = 4) -> int:
        """Zero-pad up to the next `alignment` boundary and return how many bytes went in.

        Formats that keep 4-byte fields after an odd number of 16-bit indices need this, or every field after them reads shifted."""
        remainder = self.tell() % alignment
        if remainder == 0: return 0

        padding = alignment - remainder
        self.write_bytes(b"\x00" * padding)
        return padding

    def tell(self) -> int:
        """Where are we currently in writing?"""
        return self.offset if self.raw else self.file.tell()
    
    def seek(self, position: int) -> None:
        """Move the write cursor to a specific location."""
        if (self.raw): self.offset = position
        else: self.file.seek(position)

    def ascii_string(self, text: str) -> None:
        """Write an ASCII string, advancing by its length in bytes."""
        self.write_bytes(text.encode('ascii'))

    def fixed_string(self, text: str, length: int, encoding: str = 'ascii') -> None:
        """Write a fixed-width, null-padded string field, truncating anything too long."""
        encoded = text.encode(encoding, 'ignore')[:length]
        self.write_bytes(encoded + b'\x00' * (length - len(encoded)))

    def num_string(self, text: str) -> None:
        """Write a string but the length of it first then the string afterwards. Moves the position forward by 4 bytes + the length of the text string."""
        self.uint32(len(text))
        self.ascii_string(text)

    # ===================================================================================================================================================================

    # ===========
    # DATA TYPES 
    # ===========

    # ======
    # BYTES
    # ======

    def byte(self, value: int) -> int:
        """Write a signed 8-bit integer and advance the position forward by 1 byte."""
        return self.write("b", value)[0]

    def ubyte(self, value: int) -> int:
        """Write an unsigned 8-bit integer and advance the position forward by 1 byte."""
        return self.write("B", value)[0]

    # =======
    # SHORTS
    # =======

    def short(self, value: int) -> int:
        """Write a signed 16-bit integer and advance the position forward by 2 bytes."""
        return self.write("h", value)[0]

    def ushort(self, value: int) -> int:
        """Write an unsigned 16-bit integer and advance the position forward by 2 bytes."""
        return self.write("H", value)[0]
    
    # =========
    # INTEGERS
    # =========

    def int32(self, value: int) -> int:
        """Write a signed 32-bit integer and advance the position forward by 4 bytes."""
        return self.write("i", value)[0]

    def uint32(self, value: int) -> int:
        """Write an unsigned 32-bit integer and advance the position forward by 4 bytes."""
        return self.write("I", value)[0]

    def int64(self, value: int) -> int:
        """Write a signed 64-bit integer and advance the position forward by 8 bytes."""
        return self.write("q", value)[0]

    def uint64(self, value: int) -> int:
        """Write an unsigned 64-bit integer and advance the position forward by 8 bytes."""
        return self.write("Q", value)[0]
    
    # =======
    # FLOATS
    # =======

    def hfloat16(self, value: float) -> float:
        """Write a signed 16-bit half-precision floating point value and advance the position forward by 2 bytes."""
        return self.write("e", value)[0]

    def float32(self, value: float) -> float:
        """Write a signed 32-bit floating point value and advance the position forward by 4 bytes."""
        return self.write("f", value)[0]
    
    # ===================================================================================================================================================================

    # ========
    # VECTORS
    # ========

    # ======
    # BYTES
    # ======

    def vec3sb(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three signed 8-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 3 bytes."""
        return self.write("3b", *value)
    
    def vec3ub(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three unsigned 8-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 3 bytes."""
        return self.write("3B", *value)
    
    def vec4sb(self, value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Write four signed 8-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 4 bytes."""
        return self.write("4b", *value)
    
    def vec4ub(self, value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Write four unsigned 8-bit numbers and return them as a 4-point vector tuple. Advances the position forward by 4 bytes."""
        return self.write("4B", *value)

    # =======
    # SHORTS
    # =======

    def vec2ss(self, value: tuple[int, int]) -> tuple[int, int]:
        """Write two signed 16-bit numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.write("2h", *value)
    
    def vec2us(self, value: tuple[int, int]) -> tuple[int, int]:
        """Write two unsigned 16-bit numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.write("2H", *value)
        
    def vec3ss(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three signed 16-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.write("3h", *value)
    
    def vec3us(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three unsigned 16-bit numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.write("3H", *value)

    def vec4ss(self, value: tuple[int, int, int, int]) -> bytes:
        """Write four signed 16-bit numbers as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("4h", *value)

    def vec4us(self, value: tuple[int, int, int, int]) -> bytes:
        """Write four unsigned 16-bit numbers as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("4H", *value)

    # =========
    # INTEGERS
    # =========

    def vec2si(self, value: tuple[int, int]) -> tuple[int, int]:
        """Write two 32-bit signed integers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("2i", *value)
    
    def vec2ui(self, value: tuple[int, int]) -> tuple[int, int]:
        """Write two 32-bit unsigned integers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("2I", *value)
    
    def vec3si(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three 32-bit signed integers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.write("3i", *value)
    
    def vec3ui(self, value: tuple[int, int, int]) -> tuple[int, int, int]:
        """Write three 32-bit unsigned integers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.write("3I", *value)

    def vec4si(self, value: tuple[int, int, int, int]) -> bytes:
        """Write four 32-bit signed integers and return them as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.write("4i", *value)

    def vec4ui(self, value: tuple[int, int, int, int]) -> bytes:
        """Write four 32-bit unsigned integers and return them as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.write("4I", *value)

    # ============
    # HALF-FLOATS
    # ============

    def vec2hf(self, value: tuple[float, float]) -> tuple[float, float]:
        """Write two 16-bit half-precision floating point numbers and return them as a 2-point vector tuple. Advances the position forward by 4 bytes."""
        return self.write("2e", *value)

    def vec3hf(self, value: tuple[float, float, float]) -> bytes:
        """Write three 16-bit half-precision floating point numbers and return them as a 3-point vector tuple. Advances the position forward by 6 bytes."""
        return self.write("3e", *value)
    
    def vec4hf(self, value: tuple[float, float, float]) -> bytes:
        """Write four 16-bit half-precision floating point numbers and return them as a 4-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("4e", *value)

    # =======
    # FLOATS
    # =======

    def vec2f(self, value: tuple[float, float]) -> tuple[float, float]:
        """Write two 32-bit floating point numbers and return them as a 2-point vector tuple. Advances the position forward by 8 bytes."""
        return self.write("2f", *value)

    def vec3f(self, value: tuple[float, float, float]) -> tuple[float, float, float]:
        """Write three 32-bit floating point numbers and return them as a 3-point vector tuple. Advances the position forward by 12 bytes."""
        return self.write("3f", *value)
    
    def vec4f(self, value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Write four 32-bit floating point numbers and return them as a 4-point vector tuple. Advances the position forward by 16 bytes."""
        return self.write("4f", *value)
    
# ===================================================================================================================================================================

# =================
# PACKING HELPERS
# =================

def record_size(fmt: str, is_little_endian: bool = True) -> int:
    """Bytes one record of a Reader/Writer format string occupies (explicit byte order, no alignment padding)."""
    return struct.calcsize(("<" if is_little_endian else ">") + fmt)

def bfloat16_from_bits(bits: int) -> float:
    """A bfloat16 bit pattern (the low 16 bits of `bits`) as a Python float."""
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]

# ===================================================================================================================================================================

# ======================
# GAME SPECIFIC METHODS
# ======================

def read_package_bytes(path: str) -> bytes:
    """Perfect Dark Zero: The bytes of a CAFF package, inflated in memory when the file is a shipping one. Shipping packages are a single
    zlib stream (first bytes 78 01: deflate at the fastest level, no preset dictionary); inflated ones start with "CAFF"."""
    with open(path, "rb") as package_file: raw = package_file.read()
    if raw[:4] == b"CAFF": return raw
    if len(raw) < 2 or raw[0] != 0x78 or ((raw[0] << 8) | raw[1]) % 31 != 0:
        raise ValueError(f"Neither a CAFF package nor a zlib-compressed one (starts with {raw[:4].hex(' ')})")
    inflater = zlib.decompressobj()
    data = inflater.decompress(raw) + inflater.flush()
    if not inflater.eof: raise ValueError("The compressed package ends before its zlib stream does (truncated file?)")
    if data[:4] != b"CAFF": raise ValueError(f"The package inflated, but isn't a CAFF package (starts with {data[:4].hex(' ')})")
    return data
