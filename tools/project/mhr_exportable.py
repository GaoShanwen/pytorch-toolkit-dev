"""Dense, ONNX-safe MHR evaluator using buffers from the supplied TorchScript asset.

Quaternion convention: xyzw. Skeleton state: translation, quaternion, scale.
Sparse corrective projection and skinning are converted to dense/gather operations
once, avoiding sparse_coo_tensor and TorchScript control-flow export failures.
"""
import torch
from torch import nn
import torch.nn.functional as F


def multiply(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw*bx + ax*bw + ay*bz - az*by,
                        aw*by - ax*bz + ay*bw + az*bx,
                        aw*bz + ax*by - ay*bx + az*bw,
                        aw*bw - ax*bx - ay*by - az*bz), -1)


def rotate(q, v):
    xyz = q[..., :3]
    t = 2 * torch.cross(xyz.expand_as(v), v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(xyz.expand_as(t), t, dim=-1)


def euler_quaternion(angles):
    x, y, z = (angles * 0.5).unbind(-1)
    sx, sy, sz = x.sin(), y.sin(), z.sin()
    cx, cy, cz = x.cos(), y.cos(), z.cos()
    return torch.stack((sx*cy*cz-cx*sy*sz, cx*sy*cz+sx*cy*sz,
                        cx*cy*sz-sx*sy*cz, cx*cy*cz+sx*sy*sz), -1)


class ExportableMHR(nn.Module):
    def __init__(self, source, correctives=True):
        super().__init__()
        source = source.cpu()
        self.correctives = correctives
        character = source.character_torch
        self.parents = character.skeleton.joint_parents.tolist()
        depths = []
        for parent in self.parents:
            depths.append(0 if parent < 0 else depths[parent] + 1)
        ordered = []
        self.levels = []
        for depth in range(max(depths) + 1):
            indices = [i for i, d in enumerate(depths) if d == depth]
            parents = [ordered.index(self.parents[i]) for i in indices] if depth else []
            self.register_buffer(f"level_{depth}", torch.tensor(indices, dtype=torch.long))
            self.register_buffer(f"parents_{depth}", torch.tensor(parents, dtype=torch.long))
            self.levels.append(depth)
            ordered.extend(indices)
        self.register_buffer("joint_order", torch.tensor([ordered.index(i) for i in range(len(ordered))]))
        for name, tensor in {
            "offsets": character.skeleton.joint_translation_offsets,
            "prerotations": character.skeleton.joint_prerotations,
            "parameter_transform": character.parameter_transform.parameter_transform,
            "shape_vectors": character.blend_shape.shape_vectors,
            "base_shape": character.blend_shape.base_shape,
            "face_vectors": source.face_expressions_model.shape_vectors,
            "inverse_bind": character.linear_blend_skinning.inverse_bind_pose,
        }.items():
            self.register_buffer(name, tensor.detach().clone())
        if correctives:
            layers = source.pose_correctives_model.pose_dirs_predictor
            sparse = layers._modules["0"]
            dense = torch.sparse_coo_tensor(sparse.sparse_indices, sparse.sparse_weight, tuple(sparse.sparse_shape)).to_dense()
            self.register_buffer("corrective_first", dense)
            self.register_buffer("corrective_last", layers._modules["2"].weight.detach().clone())
            bias = layers._modules["2"].bias
            self.register_buffer("corrective_bias", None if bias is None else bias.detach().clone())
        skinning = character.linear_blend_skinning
        vertex_ids = skinning.vert_indices_flattened.tolist()
        joint_ids = skinning.skin_indices_flattened.tolist()
        weights = skinning.skin_weights_flattened.tolist()
        influences = [[] for _ in range(self.base_shape.shape[0])]
        for vertex, joint, weight in zip(vertex_ids, joint_ids, weights):
            influences[vertex].append((joint, weight))
        count = max(map(len, influences))
        indices = torch.zeros(len(influences), count, dtype=torch.long)
        dense_weights = torch.zeros(len(influences), count)
        for v, entries in enumerate(influences):
            for j, (joint, weight) in enumerate(entries):
                indices[v, j], dense_weights[v, j] = joint, weight
        self.register_buffer("skin_indices", indices)
        self.register_buffer("skin_weights", dense_weights)

    def forward(self, shape_params, model_params, expr_params):
        params = torch.cat((model_params, torch.zeros_like(shape_params)), dim=1) @ self.parameter_transform.T
        joint = params.reshape(params.shape[0], len(self.parents), 7)
        translation = joint[..., :3] + self.offsets
        quaternion = multiply(self.prerotations, euler_quaternion(joint[..., 3:6]))
        scale = torch.exp(joint[..., 6:7] * 0.6931471824645996)
        # Evaluate a whole hierarchy level at once to keep the ONNX graph
        # compact and avoid pathological TensorRT optimization of 127 chains.
        for depth in self.levels:
            indices = getattr(self, f"level_{depth}")
            t, q, s = translation[:, indices], quaternion[:, indices], scale[:, indices]
            if depth:
                parents = getattr(self, f"parents_{depth}")
                pt, pq, ps = gt[:, parents], gq[:, parents], gs[:, parents]
                t, q, s = pt + rotate(pq, t * ps), multiply(pq, q), ps * s
                gt, gq, gs = torch.cat((gt, t), 1), torch.cat((gq, q), 1), torch.cat((gs, s), 1)
            else:
                gt, gq, gs = t, q, s
        gt, gq, gs = gt[:, self.joint_order], gq[:, self.joint_order], gs[:, self.joint_order]
        skeleton = torch.cat((gt, gq, gs), dim=-1)
        rest = self.base_shape + torch.einsum("nvd,bn->bvd", self.shape_vectors, shape_params)
        rest = rest + torch.einsum("nvd,bn->bvd", self.face_vectors, expr_params)
        if self.correctives:
            x, y, z = joint[:, 2:, 3:6].unbind(-1)
            cx, cy, cz = x.cos(), y.cos(), z.cos()
            sx, sy, sz = x.sin(), y.sin(), z.sin()
            # Concatenate the first two rotation-matrix columns (MHR batch6DFromXYZ).
            features = torch.stack((cy*cz-1, cy*sz, -sy,
                                    -cx*sz+sx*sy*cz, cx*cz+sx*sy*sz-1, sx*cy), -1)
            hidden = F.relu(F.linear(features.flatten(1), self.corrective_first))
            rest = rest + F.linear(hidden, self.corrective_last, self.corrective_bias).reshape(rest.shape)
        bind_t, bind_q, bind_s = self.inverse_bind[:, :3], self.inverse_bind[:, 3:7], self.inverse_bind[:, 7:8]
        skin_q = multiply(gq, bind_q)
        skin_t = gt + rotate(gq, bind_t * gs)
        skin_s = gs * bind_s
        q = skin_q[:, self.skin_indices]
        t = skin_t[:, self.skin_indices]
        s = skin_s[:, self.skin_indices]
        transformed = t + rotate(q, rest[:, :, None, :].expand(-1, -1, self.skin_indices.shape[1], -1) * s)
        return (transformed * self.skin_weights[None, :, :, None]).sum(dim=2), skeleton
