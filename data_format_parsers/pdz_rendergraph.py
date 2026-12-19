# ==========================================================================================
#   PERFECT DARK ZERO: RENDERGRAPH (models and levels, "*.mb.bin" assets inside a CAFF package)
#
#   Vertices: SHORT4 positions are multiplied by the declaration's position scale, SHORT2 texture
#   coordinates by its texture coordinate scale; FLOAT3 / FLOAT2 take none. Normals, tangents and binormals are DEC3N.
#
#   Skinning: blend index / 3 is the shader's bone slot;
#   The ndRigidSkinIdx above the draw maps it to an ndMtxArray entry whose ushort is a joint of the ndSkeleton.
#   Blend weights pair lane for lane with the indices (x is the low byte of the packed dword).
#
#   Positions are centimeters, Y-Up; Triangles face counter-clockwise.
#
#   The game draws a material once per pass it has:
#   Pass 0 is the full shading pass, It's first sampler is among them whenever it binds a texture.
#   Pass 6 binds the normal map next to engine buffers.
#   Pass 7 binds the surface color (One texture in most materials, two or three in some).
# ==========================================================================================

from .pdz_caff import CaffPackage
from ..pdz_common import (NODE_CHILD, NODE_SIBLING, ND_SKELETON, ND_MTX_ARRAY, ND_RIGID_SKIN_IDX, ND_VERTEX_BUFFER, ND_PUSH_BUFFER,
                          ND_SHADER, ND_SHADER_PARAM, DECL_FLOAT1, DECL_FLOAT2, DECL_FLOAT3, DECL_FLOAT4, DECL_SHORT2, DECL_SHORT4, DECL_DEC3N,
                          DECL_UBYTE4N, DECL_D3DCOLOR, DECL_END_STREAM, USAGE_POSITION, USAGE_BLENDWEIGHT, USAGE_BLENDINDICES, USAGE_NORMAL,
                          USAGE_TEXCOORD, USAGE_COLOR, BONE_INDEX_STRIDE, TEXTURE_INDEX_DYNAMIC, SHADER_PASS_FULL, SHADER_PASS_NORMALS,
                          SHADER_PASS_COLOR, FORMAT_MASK, GPU_FORMAT_DXN, ASSET_TEXTURE, ASSET_RENDERGRAPH)
from ..utilities import index_count, triangles_from_indices, asset_stem

# ------------------------------------------------------------------------------------------
# OBJECTS
# ------------------------------------------------------------------------------------------

class Joint:
    def __init__(self):
        self.index: int = 0
        self.name: str = ""
        self.local: tuple = (0.0, 0.0, 0.0)
        """Translation from the parent."""
        self.world: tuple = (0.0, 0.0, 0.0)
        """Bind position in model space. The game's own source of truth: a few props scale their root, so parent + local doesn't add up."""
        self.parent: int = -1
        self.child: int = -1
        self.sibling: int = -1
        self.stored_index: int = 0
        self.mirror: int = -1
        """The joint on the other side (set on one side only)."""
        self.flags: int = 0

class Skeleton:
    def __init__(self, key: tuple[int, int]):
        self.key: tuple[int, int] = key
        """(section, offset) of its ndSkeleton node."""
        self.joints: list[Joint] = []

class Mesh:
    """Everything one ndVertexBuffer2 draws: the vertices its draws use (copied per bone palette when two palettes would give a vertex
    different bones), the triangles of all its draws, and one material per shader parameter node above the draws."""
    def __init__(self, name: str, key: tuple[int, int]):
        self.name: str = name
        self.key: tuple[int, int] = key
        """(section, offset) of its ndVertexBuffer2 node."""
        self.positions: list[tuple] = []
        self.normals: list[tuple] = []
        self.uvs: dict[int, list[tuple]] = {}
        """{usage index: per-vertex (u, v)}, as stored (Direct3D's V points down)."""
        self.colors: list[tuple] = []
        """Per-vertex (x, y, z, w) bytes of the COLOR element."""
        self.weights: list[list[tuple[int, float]]] = []
        """Per-vertex [(joint, weight)]; an empty list where the draw isn't skinned."""
        self.faces: list[tuple[int, int, int]] = []
        self.face_materials: list[int] = []
        """Index into `materials` per face."""
        self.materials: list[tuple[int, int]] = []
        """(section, offset) of each material's shader parameter node (or shader node)."""
        self.skeleton: tuple[int, int] | None = None
        self.draw_count: int = 0
        self.primitive_types: dict[int, int] = {}
        """{primitive type: draws}."""
        self.position_scale: float = 1.0
        self.uv_scale: float = 0.0

class Material:
    """The textures and settings of one shader parameter node, per render pass."""
    def __init__(self, key: tuple[int, int], name: str):
        self.key: tuple[int, int] = key
        self.name: str = name
        self.passes: dict[int, list[int]] = {}
        """{pass: texture table index per pixel shader sampler (TEXTURE_INDEX_DYNAMIC and up = an engine buffer)}."""
        self.alpha_reference: float = 0.0
        """Alpha test reference of the full shading pass (0 = no alpha test; any other value: the texture's alpha cuts the material out)."""
        self.base_color: int | None = None
        """Texture table index of the surface color: the first texture of the full pass that the color pass binds too, else the color
        pass's last texture, else the full pass's first one unless it's a normal map."""
        self.normal_map: int | None = None
        """Texture table index of the normal map: what the normals pass binds."""

class RenderGraph:
    """One rendergraph asset, read the way the game walks it."""
    def __init__(self, package: CaffPackage, asset: int):
        self.package: CaffPackage = package
        self.asset: int = asset
        self.name: str = package.asset_names[asset]
        self.stem: str = asset_stem(self.name)
        self.section: int = package.data_sections[asset]
        self.version: str = package.at(self.section, 0x0C).read_fixed_string(16)

        self.nodes: list[tuple[int, tuple[int, int], str, list]] = []
        """(depth, (section, offset), type name, ancestors as [(key, type)] nearest first) in the game's order."""
        self.joint_names: dict[int, str] = {}
        self.skeletons: dict[tuple[int, int], Skeleton] = {}
        self.meshes: list[Mesh] = []
        self.material_names: dict[tuple[int, int], str] = {}
        self.materials: dict[tuple[int, int], Material] = {}
        self.texture_assets: list[int | None] = []
        """Package asset index of each texture table entry."""
        self.warnings: list[str] = []

        self.read_name_table()
        self.read_texture_table()
        self.walk()
        for depth, key, type_name, ancestors in self.nodes:
            if type_name == ND_SKELETON: self.skeletons[key] = self.read_skeleton(key)
        self.read_meshes()
        for key, name in self.material_names.items(): self.materials[key] = self.read_material(key, name)

    # ------------------------------------------------------------------------------------------
    # SCENE GRAPH
    # ------------------------------------------------------------------------------------------

    def read_name_table(self):
        p = self.package
        table = p.pointer(self.section, 0x2C)
        if table is None: return
        count = p.u32(*table)
        records = p.pointer(table[0], table[1] + 4)
        if records is None: return
        for i in range(count):
            index = p.u32(records[0], records[1] + 12 * i + 8)
            if index not in self.joint_names: self.joint_names[index] = p.string(p.pointer(records[0], records[1] + 12 * i))

    def read_texture_table(self):
        """+0x54: one pointer per texture the shaders sample (+0x20 of them), each to the start of a texture asset in this package."""
        p = self.package
        table = p.pointer(self.section, 0x54)
        for i in range(p.u32(self.section, 0x20) if table else 0):
            target = p.pointer(table[0], table[1] + 4 * i)
            self.texture_assets.append(p.sections[target[0]].asset if target is not None else None)

    def walk(self):
        """Node, its children, then its siblings, from the root array (+0x24). An explicit stack keeps deep levels off Python's recursion limit."""
        p = self.package
        roots = p.pointer(self.section, 0x24)
        if roots is None: return
        root_count = p.u32(self.section, 0x28)
        stack = []
        for i in reversed(range(root_count)):
            root = p.pointer(roots[0], roots[1] + 4 * i)
            if root is not None: stack.append((root, 0, []))
        seen = set()
        while stack:
            key, depth, ancestors = stack.pop()
            if key in seen: self.warnings.append(f"node {key} reached twice"); continue
            seen.add(key)
            type_name = p.string(p.pointer(*key))
            self.nodes.append((depth, key, type_name, ancestors))
            sibling = p.pointer(key[0], key[1] + NODE_SIBLING)
            if sibling is not None: stack.append((sibling, depth, ancestors))
            child = p.pointer(key[0], key[1] + NODE_CHILD)
            if child is not None: stack.append((child, depth + 1, [(key, type_name)] + ancestors))

    @staticmethod
    def nearest(ancestors: list, type_name: str) -> tuple[int, int] | None:
        for key, name in ancestors:
            if name == type_name: return key
        return None

    # ------------------------------------------------------------------------------------------
    # SKELETON AND SKINNING
    # ------------------------------------------------------------------------------------------

    def read_skeleton(self, key: tuple[int, int]) -> Skeleton:
        p = self.package
        skeleton = Skeleton(key)
        count = p.u32(key[0], key[1] + 0x30) & 0xFFFF
        joints = p.pointer(key[0], key[1] + 0x34)
        if joints is None: return skeleton
        for i in range(count):
            r = p.at(joints[0], joints[1] + 36 * i)
            joint = Joint()
            joint.index = i
            joint.local = r.vec3f()
            joint.world = r.vec3f()
            joint.parent, joint.child, joint.sibling, joint.stored_index, joint.mirror = r.read("5h")
            joint.flags = r.ushort()
            joint.name = self.joint_names.get(i) or f"joint_{i}"
            skeleton.joints.append(joint)
        return skeleton

    def palette_joints(self, ancestors: list) -> tuple[list[int] | None, tuple[int, int] | None]:
        """Joint per shader bone slot for a draw: its ndRigidSkinIdx palette -> ndMtxArray entries -> joints of the ndSkeleton above."""
        p = self.package
        rigid = self.nearest(ancestors, ND_RIGID_SKIN_IDX)
        matrices = self.nearest(ancestors, ND_MTX_ARRAY)
        skeleton = self.nearest(ancestors, ND_SKELETON)
        if rigid is None or matrices is None: return None, skeleton
        entries = p.pointer(matrices[0], matrices[1] + 0x30)
        entry_count = p.u32(matrices[0], matrices[1] + 0x34)
        palette = p.pointer(rigid[0], rigid[1] + 0x30)
        slot_count = p.u32(rigid[0], rigid[1] + 0x34)
        joints = []
        for slot in range(slot_count if palette else 0):
            entry = p.u8(palette[0], palette[1] + slot)
            joints.append(p.u16(entries[0], entries[1] + 8 * entry) if entries is not None and entry < entry_count else -1)
        return joints, skeleton

    # ------------------------------------------------------------------------------------------
    # VERTICES
    # ------------------------------------------------------------------------------------------

    def declarations(self, vb: tuple[int, int]) -> list[tuple[int, int]]:
        """The vertex buffer's plain per-pass declarations (the alternate set at +8 is left out)."""
        p = self.package
        declaration_set = p.pointer(vb[0], vb[1] + 0x34)
        if declaration_set is None: return []
        passes = p.u32(*declaration_set)
        array = p.pointer(declaration_set[0], declaration_set[1] + 4)
        if array is None: return []
        found = []
        for i in range(passes):
            declaration = p.pointer(array[0], array[1] + 4 * i)
            if declaration is not None: found.append(declaration)
        return found

    def elements(self, declaration: tuple[int, int]) -> list[tuple[int, int, int, int, int]]:
        """(stream, offset, type, usage, usage index) per vertex element."""
        p = self.package
        start = p.pointer(declaration[0], declaration[1] + 0x1C)
        out = []
        if start is None: return out
        for i in range(64):
            r = p.at(start[0], start[1] + 12 * i)
            stream, offset, element_type, method, usage, usage_index = r.read("HHIBBB")
            if stream == DECL_END_STREAM: break
            out.append((stream, offset, element_type, usage, usage_index))
        return out

    def read_vertices(self, vb: tuple[int, int]) -> dict | None:
        """Every vertex of the buffer, decoded with the pass declaration that has the most elements (the main pass carries them all)."""
        p = self.package
        best, best_elements = None, []
        for declaration in self.declarations(vb):
            elements = self.elements(declaration)
            if len(elements) > len(best_elements): best, best_elements = declaration, elements
        records = p.pointer(vb[0], vb[1] + 0x30)
        record_count = p.u32(vb[0], vb[1] + 0x38)
        if best is None or records is None or record_count == 0: return None

        position_scale = p.f32(best[0], best[1] + 0x34)
        uv_scale = p.f32(best[0], best[1] + 0x38)
        stream_count = p.u8(best[0], best[1] + 8)
        stream_records = p.pointer(*best)
        record_of_stream = [p.u8(stream_records[0], stream_records[1] + s) for s in range(stream_count)] if stream_records else [0]

        stride0 = p.u32(records[0], records[1])
        vertex_count = p.u32(records[0], records[1] + 16) // stride0 if stride0 else 0
        out = dict(count=vertex_count, position_scale=position_scale, uv_scale=uv_scale, position=None, normal=None, uv={}, color=None, indices=None, weights=None)

        for stream, offset, element_type, usage, usage_index in best_elements:
            record = record_of_stream[stream] if stream < len(record_of_stream) else 0
            if record >= record_count: continue
            stride = p.u32(records[0], records[1] + 20 * record)
            data = p.pointer(records[0], records[1] + 20 * record + 12)
            if data is None or stride == 0: continue
            base = p.sections[data[0]].file_offset + data[1] + offset
            r = p.reader
            values = []
            for i in range(vertex_count):
                r.seek(base + i * stride)
                values.append(read_element(r, element_type))
            if usage == USAGE_POSITION and usage_index == 0:
                scale = position_scale if element_type == DECL_SHORT4 else 1.0
                out["position"] = [(v[0] * scale, v[1] * scale, v[2] * scale) for v in values]
            elif usage == USAGE_NORMAL and element_type == DECL_DEC3N: out["normal"] = values
            elif usage == USAGE_TEXCOORD and element_type in (DECL_SHORT2, DECL_FLOAT2):
                scale = uv_scale if element_type == DECL_SHORT2 else 1.0
                out["uv"][usage_index] = [(v[0] * scale, v[1] * scale) for v in values]
            elif usage == USAGE_COLOR and element_type in (DECL_UBYTE4N, DECL_D3DCOLOR): out["color"] = values
            elif usage == USAGE_BLENDINDICES: out["indices"] = values
            elif usage == USAGE_BLENDWEIGHT and element_type == DECL_UBYTE4N: out["weights"] = values
        if out["position"] is None: return None
        return out

    # ------------------------------------------------------------------------------------------
    # MATERIALS
    # ------------------------------------------------------------------------------------------

    def read_material(self, key: tuple[int, int], name: str) -> Material:
        """The samplers of every pass of a shader parameter node (a shader or vertex buffer key, used when a draw has no parameter node,
        gives a material without textures)."""
        p = self.package
        material = Material(key, name)
        if p.string(p.pointer(*key)) != ND_SHADER_PARAM: return material
        pass_set = p.pointer(key[0], key[1] + 0x30)
        if pass_set is None: return material
        entries = p.pointer(pass_set[0], pass_set[1] + 4)
        for pass_index in range(p.u32(*pass_set) if entries else 0):
            parameters = p.pointer(entries[0], entries[1] + 40 * pass_index)
            if parameters is None: continue
            samplers = p.pointer(parameters[0], parameters[1] + 0x10)
            count = p.u8(parameters[0], parameters[1] + 0x14)
            material.passes[pass_index] = [p.u32(samplers[0], samplers[1] + 36 * s) for s in range(count)] if samplers else []
            if pass_index == SHADER_PASS_FULL: material.alpha_reference = p.f32(parameters[0], parameters[1] + 0x18)

        def static(indices): return [i for i in indices if i < TEXTURE_INDEX_DYNAMIC and i < len(self.texture_assets)]
        full, color_pass = static(material.passes.get(SHADER_PASS_FULL, [])), static(material.passes.get(SHADER_PASS_COLOR, []))
        # When the color pass binds more than one texture (a skin or eye mask next to the color), the color is the one the full
        # pass binds too: true of all 373 such materials that have a full-pass texture. A color pass texture the full pass doesn't
        # bind (its first sampler is a normal map, say) is the color on its own.
        shared = [i for i in full if i in color_pass]
        if shared: material.base_color = shared[0]
        elif color_pass: material.base_color = color_pass[-1]
        elif full and self.texture_format(full[0]) != GPU_FORMAT_DXN: material.base_color = full[0]
        # The normals pass binds the DXN normal map in all but one material of the game (that one binds a DXT1 there).
        normals = [i for i in static(material.passes.get(SHADER_PASS_NORMALS, [])) if self.texture_format(i) == GPU_FORMAT_DXN]
        material.normal_map = normals[0] if normals else None
        if material.normal_map is not None and material.base_color == material.normal_map: material.base_color = None
        return material

    def texture_format(self, index: int) -> int | None:
        """GPU format of the texture at this texture table index (None when the entry isn't a texture asset)."""
        asset = self.texture_assets[index]
        if asset is None or self.package.asset_type(asset) != ASSET_TEXTURE: return None
        return self.package.u32(self.package.data_sections[asset], 0x18) & FORMAT_MASK

    # ------------------------------------------------------------------------------------------
    # MESHES
    # ------------------------------------------------------------------------------------------

    def read_draws(self, pb: tuple[int, int]) -> list[tuple[int, list[int]]]:
        """(primitive type, indices) per draw of an ndPushBuffer."""
        p = self.package
        count = p.u32(pb[0], pb[1] + 0x30)
        wide = p.u8(pb[0], pb[1] + 0x49)
        data = p.pointer(pb[0], pb[1] + 0x3C)
        types = p.pointer(pb[0], pb[1] + 0x40)
        counts = p.pointer(pb[0], pb[1] + 0x44)
        draws = []
        if data is None or types is None or counts is None: return draws
        for i in range(count):
            primitive_type = p.u32(types[0], types[1] + 4 * i)
            n = index_count(primitive_type, p.u32(counts[0], counts[1] + 4 * i))
            indices_at = p.pointer(data[0], data[1] + 4 * i)
            if indices_at is None or n == 0: self.warnings.append(f"draw {i} of push buffer {pb}: primitive type {primitive_type} skipped"); continue
            r = p.at(*indices_at)
            indices = [r.uint32() for _ in range(n)] if wide else [r.ushort() for _ in range(n)]
            draws.append((primitive_type, indices))
        return draws

    def read_meshes(self):
        vertex_cache = {}
        meshes: dict[tuple[int, int], Mesh] = {}
        for depth, key, type_name, ancestors in self.nodes:
            if type_name != ND_PUSH_BUFFER: continue
            vb = self.nearest(ancestors, ND_VERTEX_BUFFER)
            if vb is None: self.warnings.append(f"push buffer {key} has no vertex buffer above it"); continue
            if vb not in vertex_cache: vertex_cache[vb] = self.read_vertices(vb)
            vertices = vertex_cache[vb]
            if vertices is None: self.warnings.append(f"vertex buffer {vb}: no usable declaration"); continue

            mesh = meshes.get(vb)
            if mesh is None:
                mesh = meshes[vb] = Mesh(f"{self.stem}_{len(meshes)}", vb)
                mesh.position_scale, mesh.uv_scale = vertices["position_scale"], vertices["uv_scale"]
                mesh.remap = {}
            palette, skeleton = self.palette_joints(ancestors)
            if skeleton is not None and mesh.skeleton is None: mesh.skeleton = skeleton

            material_key = self.nearest(ancestors, ND_SHADER_PARAM) or self.nearest(ancestors, ND_SHADER) or vb
            if material_key not in self.material_names: self.material_names[material_key] = f"{self.stem}_Shader_{len(self.material_names)}"
            if material_key not in mesh.materials: mesh.materials.append(material_key)
            material_index = mesh.materials.index(material_key)
            palette_id = tuple(palette) if palette is not None else None

            for primitive_type, indices in self.read_draws(key):
                mesh.draw_count += 1
                mesh.primitive_types[primitive_type] = mesh.primitive_types.get(primitive_type, 0) + 1
                for triangle in triangles_from_indices(indices, primitive_type):
                    face = []
                    for source in triangle:
                        if source >= vertices["count"]: face = None; break
                        new = mesh.remap.get((source, palette_id))
                        if new is None: new = mesh.remap[(source, palette_id)] = self.add_vertex(mesh, vertices, source, palette)
                        face.append(new)
                    if face is None: self.warnings.append(f"{mesh.name}: index past the vertex buffer"); continue
                    mesh.faces.append(tuple(face))
                    mesh.face_materials.append(material_index)
        for mesh in meshes.values():
            del mesh.remap
            self.meshes.append(mesh)

    def add_vertex(self, mesh: Mesh, vertices: dict, source: int, palette: list[int] | None) -> int:
        mesh.positions.append(vertices["position"][source])
        if vertices["normal"] is not None: mesh.normals.append(vertices["normal"][source])
        for layer, uvs in vertices["uv"].items(): mesh.uvs.setdefault(layer, []).append(uvs[source])
        if vertices["color"] is not None: mesh.colors.append(vertices["color"][source])
        # One entry per vertex, empty when the draw isn't skinned, so the list always lines up with the positions.
        influence = {}
        if palette is not None and vertices["indices"] is not None:
            lanes = vertices["indices"][source]
            # Rigid meshes carry no weights: the whole vertex follows the bone in lane x.
            weights = vertices["weights"][source] if vertices["weights"] is not None else (255, 0, 0, 0)
            for lane in range(4):
                if weights[lane] == 0: continue
                slot = int(lanes[lane]) // BONE_INDEX_STRIDE
                joint = palette[slot] if 0 <= slot < len(palette) else -1
                if joint < 0: continue
                influence[joint] = influence.get(joint, 0.0) + weights[lane] / 255.0
        mesh.weights.append(sorted(influence.items()))
        return len(mesh.positions) - 1

# ------------------------------------------------------------------------------------------
# ELEMENT DECODING
# ------------------------------------------------------------------------------------------

def read_element(reader, element_type: int) -> tuple:
    """One vertex element as a tuple of lanes (XYZW Order)."""
    if element_type == DECL_FLOAT3:  return reader.vec3f()
    if element_type == DECL_FLOAT2:  return reader.vec2f()
    if element_type == DECL_FLOAT4:  return reader.vec4f()
    if element_type == DECL_FLOAT1:  return (reader.float32(),)
    if element_type == DECL_SHORT4:  return reader.vec4ss()
    if element_type == DECL_SHORT2:  return reader.vec2ss()
    if element_type == DECL_DEC3N:   return reader.dec3n()
    if element_type == DECL_UBYTE4N: return reader.ubyte4_lanes()
    if element_type == DECL_D3DCOLOR:
        a, r, g, b = reader.vec4ub() # A D3DCOLOR dword is ARGB (Read as RGBA lanes)
        return (r, g, b, a)
    return (reader.uint32(),)

def read_rendergraphs(package: CaffPackage, name_filter: str = "") -> list[RenderGraph]:
    """Every rendergraph of the package whose asset name contains `name_filter` (case-insensitive)."""
    wanted = name_filter.lower()
    graphs = []
    for asset in package.assets_of_type(ASSET_RENDERGRAPH):
        if wanted and wanted not in package.asset_names[asset].lower(): continue
        graphs.append(RenderGraph(package, asset))
    return graphs
