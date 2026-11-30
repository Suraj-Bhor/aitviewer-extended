import numpy as np
import torch

from aitviewer.renderables.meshes import Meshes
from aitviewer.renderables.skeletons import Skeletons
from aitviewer.scene.node import Node
from aitviewer.utils import to_numpy


def _parameter_array(value, width, name):
    if value is None:
        return np.zeros((1, width), dtype=np.float32)
    if torch.is_tensor(value):
        value = to_numpy(value)
    values = np.atleast_2d(np.asarray(value, dtype=np.float32))
    if values.ndim != 2 or values.shape[1] != width or len(values) == 0:
        raise ValueError(f"{name} must have shape ({width},) or (frames, {width}), got {values.shape}")
    return values


class MHRSequence(Node):
    """Display and edit a sequence from Meta's released MHR TorchScript model.

    Pass a loaded mhr_model.pt and optional NumPy arrays or tensors in native
    parameter order. A single row is shared initially; GUI edits affect one frame.
    Mesh and skeleton positions are displayed in metres.
    """

    def __init__(
        self, model, model_parameters=None, identity_coeffs=None, face_expr_coeffs=None, show_skeleton=False, **kwargs
    ):
        self.model = model
        character = model.character_torch
        num_shapes = model.get_num_identity_blendshapes()
        # The scripted rig lists its identity blendshapes after its motion channels.
        self.pose_names = model.get_parameter_names()[:-num_shapes]
        self._pose_limits = to_numpy(model.get_parameter_limits())
        pose = _parameter_array(model_parameters, len(self.pose_names), "model_parameters")
        shape = _parameter_array(identity_coeffs, num_shapes, "identity_coeffs")
        expression = _parameter_array(face_expr_coeffs, model.get_num_face_expression_blendshapes(), "face_expr_coeffs")
        frames = max(len(pose), len(shape), len(expression))
        if any(len(values) not in (1, frames) for values in (pose, shape, expression)):
            raise ValueError("Pose, identity and expression must have one row or the same number of frames")
        super().__init__(n_frames=frames, **kwargs)
        self.model_parameters, self.identity_coeffs, self.face_expr_coeffs = (
            np.broadcast_to(values, (frames, values.shape[1])).copy() for values in (pose, shape, expression)
        )
        self._pose_index = self._shape_index = 0

        vertices, joints = self._evaluate(0, frames)
        self.mesh_seq = Meshes(
            vertices, to_numpy(character.mesh.faces), name="Mesh", material=self.material, is_selectable=False
        )
        parents = to_numpy(character.skeleton.joint_parents)
        bones = np.column_stack((parents, np.arange(len(parents))))
        self.skeleton_seq = Skeletons(joints, bones, name="Skeleton")
        self.add(self.mesh_seq)
        self.add(self.skeleton_seq, enabled=show_skeleton)

    @torch.no_grad()
    def _evaluate(self, start, stop):
        character = self.model.character_torch
        rest = character.mesh.rest_vertices
        vertices = np.empty((stop - start, rest.shape[-2], 3), dtype=np.float32)
        joints = np.empty((stop - start, len(character.skeleton.joint_parents), 3), dtype=np.float32)
        inputs = (self.identity_coeffs, self.model_parameters, self.face_expr_coeffs)
        # Bound the temporary memory used by skinning and pose correctives.
        for offset in range(0, len(vertices), 32):
            batch = slice(start + offset, min(start + offset + 32, stop))
            mesh, state = self.model(*(torch.as_tensor(values[batch], device=rest.device) for values in inputs))
            vertices[offset : offset + 32] = to_numpy(mesh) * 0.01
            joints[offset : offset + 32] = to_numpy(state[..., :3]) * 0.01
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
        _, self._pose_index = imgui.combo("Pose channel", self._pose_index, self.pose_names)
        lower, upper = self._pose_limits[self._pose_index]
        changed_pose, pose = imgui.drag_float(
            "Pose value", self.model_parameters[frame, self._pose_index], 0.01, float(lower), float(upper)
        )
        _, self._shape_index = imgui.slider_int(
            "Shape coefficient", self._shape_index, 0, self.identity_coeffs.shape[1] - 1
        )
        changed_shape, shape = imgui.drag_float("Shape value", self.identity_coeffs[frame, self._shape_index], 0.02)
        if changed_pose or changed_shape:
            self.model_parameters[frame, self._pose_index] = pose
            self.identity_coeffs[frame, self._shape_index] = shape
            self.redraw(current_frame_only=True)
