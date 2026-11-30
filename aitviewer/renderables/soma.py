import numpy as np
import torch

from aitviewer.renderables.meshes import Meshes
from aitviewer.renderables.skeletons import Skeletons
from aitviewer.scene.node import Node
from aitviewer.utils import to_numpy


def _frames(value, shape, name):
    if value is None:
        return np.zeros((1, *shape), dtype=np.float32)
    if torch.is_tensor(value):
        value = to_numpy(value)
    array = np.asarray(value, dtype=np.float32)
    if array.shape == shape:
        array = array[None]
    if array.shape[1:] != shape or not len(array):
        raise ValueError(f"{name} must have shape {shape} or (frames, {', '.join(map(str, shape))}), got {array.shape}")
    return array


class SOMASequence(Node):
    """Display a SOMA-X body sequence with editable joint rotations and identity coefficients.

    Poses are local rotation vectors in radians, in public joint order after the virtual Root.
    Translation uses the layer's output unit. Single-frame inputs broadcast across the sequence.
    """

    def __init__(self, layer, poses=None, identity_coeffs=None, transl=None, show_skeleton=False, **kwargs):
        self.layer = layer
        self.pose_names = list(layer.public_joint_names[1:])
        pose = _frames(poses, (len(self.pose_names), 3), "poses")
        identity = _frames(identity_coeffs, (layer.identity_model.num_identity_coeffs,), "identity_coeffs")
        translation = _frames(transl, (3,), "transl")
        frames = max(map(len, (pose, identity, translation)))
        if any(len(values) not in (1, frames) for values in (pose, identity, translation)):
            raise ValueError("Pose, identity and translation must each have one frame or the sequence length")
        super().__init__(n_frames=frames, **kwargs)
        self.poses, self.identity_coeffs, self.transl = (
            np.broadcast_to(values, (frames, *values.shape[1:])).copy() for values in (pose, identity, translation)
        )
        self._pose_index = self._shape_index = 0

        vertices, joints = self._evaluate(0, frames)
        self.mesh_seq = Meshes(
            vertices, to_numpy(layer.faces), name="Mesh", material=self.material, is_selectable=False
        )
        parents = to_numpy(layer.output_joint_parent_ids)
        bones = np.column_stack((parents, np.arange(len(parents))))
        self.skeleton_seq = Skeletons(joints, bones, name="Skeleton", is_selectable=False)
        self.add(self.mesh_seq)
        self.add(self.skeleton_seq, enabled=show_skeleton)

    @torch.no_grad()
    def _evaluate(self, start, stop):
        layer = self.layer
        device = layer.faces.device
        scale = layer.output_unit.meters_per_unit
        vertices = np.empty((stop - start, len(layer.bind_shape), 3), dtype=np.float32)
        joints = np.empty((stop - start, len(layer.public_joint_names), 3), dtype=np.float32)
        # Fit a shared identity once, then bound the working set of pose correctives and skinning.
        identity = self.identity_coeffs[start:stop]
        correctives = layer.correctives_model is not None and layer.procedural_transforms is not None
        repose = layer.procedural_transforms is not None
        shared = np.all(identity == identity[:1])
        if shared:
            layer.prepare_identity(torch.as_tensor(identity[:1], device=device), repose_to_bind_pose=repose)
        for i in range(start, stop, 16):
            batch = slice(i, min(i + 16, stop))
            if not shared:
                layer.prepare_identity(
                    torch.as_tensor(self.identity_coeffs[batch], device=device), repose_to_bind_pose=repose
                )
            out = layer.pose(
                torch.as_tensor(self.poses[batch], device=device),
                transl=torch.as_tensor(self.transl[batch], device=device),
                apply_correctives=correctives,
            )
            dest = slice(i - start, batch.stop - start)
            vertices[dest] = to_numpy(out["vertices"]) * scale
            joints[dest] = to_numpy(out["transforms"][..., :3, 3]) * scale
        return vertices, joints

    @property
    def bounds(self):
        return self.mesh_seq.bounds

    @property
    def current_bounds(self):
        return self.mesh_seq.current_bounds

    def redraw(self, current_frame_only=False, **kwargs):
        if current_frame_only:
            frame = self.current_frame_id
            vertices, joints = self._evaluate(frame, frame + 1)
            self.mesh_seq.current_vertices = vertices[0]
            self.skeleton_seq.current_joint_positions = joints[0]
        else:
            self.mesh_seq.vertices, self.skeleton_seq.joint_positions = self._evaluate(0, self.n_frames)
        super().redraw(current_frame_only=current_frame_only, **kwargs)

    def gui(self, imgui):
        frame = self.current_frame_id
        _, self._pose_index = imgui.combo("Joint", self._pose_index, self.pose_names)
        pose = self.poses[frame, self._pose_index]
        changed_pose, angles = imgui.drag_float3("Rotation vector (deg)", *np.degrees(pose), 0.5)
        _, self._shape_index = imgui.slider_int(
            "Shape coefficient", self._shape_index, 0, self.identity_coeffs.shape[1] - 1
        )
        changed_shape, value = imgui.drag_float("Shape value", self.identity_coeffs[frame, self._shape_index], 0.02)
        if changed_pose or changed_shape:
            if changed_pose:
                pose[:] = np.radians(angles)
            if changed_shape:
                self.identity_coeffs[frame, self._shape_index] = value
            self.redraw(current_frame_only=True)
