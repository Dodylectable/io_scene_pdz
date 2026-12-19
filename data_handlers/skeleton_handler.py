# ==========================================================================================
#   SKELETON HANDLER
#       Armatures from a rendergraph's skeletons, and skinning (vertex groups + Armature
#       modifier) for the meshes drawn under them.
#
#       Bones are built in the game's own space (Y up, centimeters) under the rendergraph's
#       root empty, which does the turn to Z up and the scale to meters. A bone's head is its
#       joint's bind position in model space; its tail points at its first child (the game
#       stores positions only, no rest rotations). Bone names are the joint names from the
#       rendergraph's name table, so vertex groups match them one to one.
# ==========================================================================================

import bpy
from mathutils import Vector
from ..data_format_parsers.pdz_rendergraph import Skeleton

BONE_LENGTH = 3.0
"""Tail length (game units, centimeters) for a joint without a child to point at. A character is about 185 tall."""

MIN_BONE_LENGTH = 0.5
"""A child closer than this doesn't give the bone a usable direction."""

# ------------------------------------------------------------------------------------------
# ARMATURES
# ------------------------------------------------------------------------------------------

def joint_tail(skeleton: Skeleton, index: int) -> Vector:
    """Head of the first child far enough away; otherwise the direction from the parent (or up for a root), BONE_LENGTH long."""
    joints = skeleton.joints
    head = Vector(joints[index].world)
    for joint in joints:
        if joint.parent == index and joint.index != index:
            tail = Vector(joint.world)
            if (tail - head).length >= MIN_BONE_LENGTH: return tail
    parent = joints[index].parent
    if 0 <= parent < len(joints):
        direction = head - Vector(joints[parent].world)
        if direction.length >= MIN_BONE_LENGTH: return head + direction.normalized() * BONE_LENGTH
    return head + Vector((0.0, BONE_LENGTH, 0.0))

def build_skeleton(skeleton: Skeleton, name: str, collection: bpy.types.Collection, parent: bpy.types.Object | None) -> tuple[bpy.types.Object, list[str]]:
    """An armature object for one ndSkeleton. Returns it with the bone name Blender gave each joint (joint names are unique in shipped
    skeletons, but Blender would suffix a repeat, and the vertex groups must use the same name)."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    obj.show_in_front = True
    collection.objects.link(obj)
    if parent is not None: obj.parent = parent

    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')

    edit_bones = []
    for joint in skeleton.joints:
        bone = data.edit_bones.new(joint.name)
        bone.head = Vector(joint.world)
        bone.tail = joint_tail(skeleton, joint.index)
        edit_bones.append(bone)
    for joint, bone in zip(skeleton.joints, edit_bones):
        if 0 <= joint.parent < len(edit_bones) and joint.parent != joint.index: bone.parent = edit_bones[joint.parent]
    bone_names = [bone.name for bone in edit_bones]

    bpy.ops.object.mode_set(mode='OBJECT')
    if previous is not None and previous.name in view_layer.objects: view_layer.objects.active = previous

    # Game data Blender has no place for: the joint's own index, its mirror joint and flags.
    for joint, bone_name in zip(skeleton.joints, bone_names):
        props = data.bones[bone_name].pdz
        props.joint_index = joint.index
        props.mirror = bone_names[joint.mirror] if 0 <= joint.mirror < len(bone_names) else ""
        props.flags = joint.flags
        props.local_offset = joint.local
    return obj, bone_names

# ------------------------------------------------------------------------------------------
# SKINNING
# ------------------------------------------------------------------------------------------

def add_vertex_weights(obj: bpy.types.Object, weights: list[list[tuple[int, float]]], bone_names: list[str] | None) -> int:
    """Vertex groups from per-vertex [(joint, weight)] lists, named after the joints' bones (`joint_<n>` without a skeleton). Vertices are
    added in buckets of equal weight, so a skin costs a few hundred group.add calls instead of one per influence. Returns the skinned
    vertex count."""
    buckets: dict[tuple[int, float], list[int]] = {}
    skinned = 0
    for vertex, influences in enumerate(weights):
        if influences: skinned += 1
        for joint, weight in influences: buckets.setdefault((joint, round(weight, 6)), []).append(vertex)
    groups = {}
    for (joint, weight), vertices in sorted(buckets.items()):
        group = groups.get(joint)
        if group is None:
            name = bone_names[joint] if bone_names is not None and 0 <= joint < len(bone_names) else f"joint_{joint}"
            group = groups[joint] = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        group.add(vertices, weight, 'REPLACE')
    return skinned

def attach_armature(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    """Parent a mesh to its armature (both in the same game space, so no offset) and give it the Armature modifier."""
    modifier = mesh_obj.modifiers.new(name="Armature", type='ARMATURE')
    modifier.object = arm_obj
    mesh_obj.parent = arm_obj
