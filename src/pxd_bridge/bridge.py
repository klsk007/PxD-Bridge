"""The 61-channel equivariant bridge and the layer readout used by v1.0.0."""

import math
import numpy as np
import torch
from e3nn import o3
from torch import nn

IRREPS = "64x0e+64x0o+20x1o+20x1e+16x2o+16x2e+8x3o+8x3e+6x4o+6x4e+5x5e+5x5o+4x6e+4x6o"
_irreps = o3.Irreps(IRREPS)
GROUPS = [(n, ir.l, ir.p, sl) for (n, ir), sl in zip(_irreps, _irreps.slices())]
# -1 in the first input denotes the axial vector formed by two polar vectors.
PAIRS = {
    (0, 1): (1, 1),
    (0, -1): (-1, 1),
    (1, -1): (1, 2),
    (1, 1): (1, 1),
    (2, -1): (1, 2),
    (2, 1): (1, 1),
    (3, -1): (1, 2),
    (3, 1): (2, 2),
    (4, -1): (2, 3),
    (4, 1): (2, 2),
    (5, -1): (2, 3),
    (5, 1): (3, 3),
    (6, 1): (3, 3),
    (6, -1): (3, 4),
}


def angular_slice(degree):
    return slice(degree**2, (degree + 1) ** 2)


def project(layer, features):
    return layer(features.transpose(1, 2)).transpose(1, 2)


def couple(left, right, coefficients):
    product = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(2)
    return product @ coefficients.flatten(0, 1)


class LayerReadout(nn.Module):
    """Degree-wise mixing of blocks 2 and 4 into disjoint halves of normalized block 7."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 5, 64, 128))

    def forward(self, x2, x4, x7):
        corrections = []
        for weights, features in zip(self.weight, (x2, x4)):
            pieces = [
                torch.einsum("oc,ncm->nom", w, features[:, :, angular_slice(ell)])
                for ell, w in enumerate(weights)
            ]
            corrections.append(torch.cat(pieces, dim=2))
        return x7 + torch.cat(corrections, dim=1)


def bond_moments(x7, z, edge, vec):
    """The four random scalar projections use block 7 *before* layer mixing."""
    center, neighbor = edge
    distance = vec.norm(dim=1)
    sh = o3.spherical_harmonics(
        list(range(7)), vec, normalize=True, normalization="component"
    )
    radii = x7.new_tensor([1.65, 2.35, 3.05, 3.75])
    radial = torch.exp(-0.5 * ((distance[:, None] - radii) / 0.48) ** 2)
    radial *= 0.5 + 0.5 * torch.cos(torch.pi * distance[:, None] / 4.0)
    fixed = (
        np.random.default_rng(163895).normal(0, 128**-0.5, (128, 4)).astype(np.float32)
    )
    scalars = x7[:, :, 0] @ torch.from_numpy(fixed).to(x7.device)
    source = torch.cat(
        [
            x7.new_ones(len(neighbor), 1),
            z[neighbor, None].float() / 35,
            scalars[neighbor],
        ],
        dim=1,
    )
    weight = (radial[:, :, None] * source[:, None, :]).flatten(1)
    return x7.new_zeros(len(z), 24, 49).index_add_(
        0, center, weight[:, :, None] * sh[:, None, :]
    )


class AtomicBridge(nn.Module):
    def __init__(self, width=61):
        super().__init__()
        self.width = width
        self.register_buffer("xscale", torch.ones(128, 25))
        self.register_buffer("gscale", torch.ones(24, 49))
        self.register_buffer("outscale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer(
            "cscale", torch.ones(3, 49)
        )  # present in the archived state
        dims = [152] * 5 + [24] * 2
        self.left = nn.ModuleList(nn.Linear(n, width, bias=False) for n in dims)
        self.right = nn.ModuleList(nn.Linear(n, width, bias=False) for n in dims)
        self.embedding = nn.Embedding(100, 16)
        self.context = nn.Sequential(
            nn.Linear(width + 16, 64),
            nn.SiLU(),
            nn.Linear(64, 64 + len(GROUPS) * width),
        )
        self.high = nn.ModuleList(nn.Linear(width, n, bias=False) for n, *_ in GROUPS)
        self.direct = nn.ModuleList(
            nn.Linear(width, n, bias=False) if p == (-1) ** ell else nn.Identity()
            for n, ell, p, _ in GROUPS
        )
        self.register_buffer("cross", o3.wigner_3j(1, 1, 1) * math.sqrt(3))
        for i, (_, ell, parity, _) in enumerate(GROUPS):
            a, b = PAIRS[ell, parity]
            self.register_buffer(
                f"cg{i}", o3.wigner_3j(abs(a), b, ell) * math.sqrt(2 * ell + 1)
            )

    def forward(self, features, geometry, z):
        features, geometry = features / self.xscale, geometry / self.gscale
        left, right = [], []
        for ell, (lmap, rmap) in enumerate(zip(self.left, self.right)):
            sl = angular_slice(ell)
            inputs = geometry[:, :, sl]
            if ell <= 4:
                inputs = torch.cat([features[:, :, sl], inputs], dim=1)
            inputs = inputs * torch.rsqrt(
                1 + inputs.square().mean(dim=-1, keepdim=True) / 36.0
            )
            left.append(project(lmap, inputs))
            right.append(project(rmap, inputs))
        env = self.context(torch.cat([left[0].squeeze(-1), self.embedding(z)], dim=1))
        gates = 1 + env[:, 64:].reshape(len(z), len(GROUPS), self.width, 1).tanh()
        axial = couple(left[1], right[1], self.cross)
        pieces = []
        for i, (_, ell, parity, _) in enumerate(GROUPS):
            a, b = PAIRS[ell, parity]
            tensor = couple(
                axial if a == -1 else left[a], right[b], getattr(self, f"cg{i}")
            )
            out = project(self.high[i], tensor * gates[:, i])
            if parity == (-1) ** ell:
                out = out + project(self.direct[i], left[ell] * gates[:, i])
            if ell == 0 and parity == 1:
                out = out + env[:, :64, None]
            pieces.append(out.flatten(1))
        hidden = torch.cat(pieces, dim=1) * self.outscale
        return torch.cat([hidden[:, :64] + self.centers[z], hidden[:, 64:]], dim=1)


class NeighborCorrection(nn.Module):
    """The trained 4 Å residual message update with eight channels per output group."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.node = nn.Sequential(nn.Linear(64, 32), nn.SiLU())
        self.radial = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 8))
        self.direction = nn.Linear(32, 7 * 8)
        self.gate = nn.Linear(32, len(GROUPS) * 8)
        self.value = nn.ModuleList(nn.Linear(n, 8, bias=False) for n, *_ in GROUPS)
        self.project = nn.ModuleList(nn.Linear(8, n, bias=False) for n, *_ in GROUPS)

    def forward(self, hidden, z, edge, vec):
        center, neighbor = edge
        scalar = torch.tanh((hidden[:, :64] - self.centers[z]) / self.scale[:64])
        context = self.node(scalar)
        dist = vec.norm(dim=1) / 4.0
        radial = self.radial(torch.stack([dist**i for i in range(1, 6)], dim=1))
        envelope = (0.5 + 0.5 * torch.cos(torch.pi * dist)).clamp_min(0)
        weight = envelope[:, None].expand(-1, 4)
        norm = hidden.new_ones(len(z), 4).index_add(0, center, weight)
        weights = (weight / norm[center]).repeat_interleave(2, dim=1)
        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        direction = self.direction(context).reshape(-1, 7, 8)
        gates = 1 + self.gate(context).reshape(-1, len(GROUPS), 8).tanh()
        pieces = []
        for i, (n, ell, parity, sl) in enumerate(GROUPS):
            group = (hidden[:, sl] / self.scale[sl]).reshape(len(z), n, 2 * ell + 1)
            if i == 0:
                group = scalar[:, :, None]
            value = project(self.value[i], group)[neighbor]
            if parity == (-1) ** ell:
                value = (
                    value
                    + direction[neighbor, ell, :, None]
                    * sh[:, None, angular_slice(ell)]
                )
            message = (weights * radial)[:, :, None] * value
            total = hidden.new_zeros(len(z), 8, 2 * ell + 1).index_add(
                0, center, message
            )
            pieces.append(
                project(self.project[i], total * gates[:, i, :, None]).flatten(1)
            )
        return hidden + torch.cat(pieces, dim=1) * self.scale
