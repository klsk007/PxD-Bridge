"""The 64-channel dual-parity O(3)-equivariant bridge used by v2.0.0."""

import math
import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3
from torch import nn

IRREPS = "64x0e+64x0o+20x1o+20x1e+16x2o+16x2e+8x3o+8x3e+6x4o+6x4e+5x5e+5x5o+4x6e+4x6o"
_irreps = o3.Irreps(IRREPS)
GROUPS = [(n, ir.l, ir.p, sl) for (n, ir), sl in zip(_irreps, _irreps.slices())]
ACTIVE_INDICES = [
    i for i, (_, ell, p, _) in enumerate(GROUPS) if not (ell == 0 and p == -1)
]
MULTI_PAIRS = {
    (0, 1): [(1, 1), (2, 2), (3, 3), (4, 4)],
    (1, -1): [(1, 2), (2, 3), (3, 4)],
    (1, 1): [(1, 1), (2, 2), (3, 3), (4, 4)],
    (2, -1): [(1, 2), (2, 3), (3, 4)],
    (2, 1): [(1, 1), (2, 2), (1, 3), (3, 3), (2, 4)],
    (3, -1): [(1, 2), (2, 3), (1, 4), (3, 4)],
    (3, 1): [(2, 2), (1, 3), (3, 3), (2, 4)],
    (4, -1): [(2, 3), (1, 4), (3, 4)],
    (4, 1): [(2, 2), (1, 3), (3, 3), (2, 4), (4, 4)],
    (5, 1): [(3, 3), (2, 4), (4, 4)],
    (5, -1): [(2, 3), (1, 4), (3, 4)],
    (6, 1): [(3, 3), (2, 4), (4, 4)],
    (6, -1): [(3, 4)],
}


def angular_slice(degree):
    return slice(degree**2, (degree + 1) ** 2)


def angular_slice_odd(degree):
    return slice(degree**2 - 1, (degree + 1) ** 2 - 1)


def project(layer, features):
    return layer(features.transpose(1, 2)).transpose(1, 2)


def couple(left, right, coefficients):
    product = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(2)
    return product @ coefficients.flatten(0, 1)


def soft_guard(x, limit=20.0):
    return x * torch.rsqrt(
        1.0 + x.square().mean(dim=-1, keepdim=True) / (limit * limit)
    )


class NormalizedDualLayerReadout(nn.Module):
    """Per-degree RMS-normalized full-channel mixing of EqV3 blocks 2, 4, and 7."""

    def __init__(self, use_odd=True):
        super().__init__()
        self.use_odd = use_odd
        self.register_buffer("x2_scale", torch.ones(128, 25))
        self.register_buffer("x4_scale", torch.ones(128, 25))
        self.register_buffer("x7_scale", torch.ones(128, 25))
        self.w2_nat = nn.Parameter(torch.zeros(5, 128, 128))
        self.w4_nat = nn.Parameter(torch.zeros(5, 128, 128))
        if use_odd:
            self.register_buffer("x2_odd_scale", torch.ones(128, 24))
            self.register_buffer("x4_odd_scale", torch.ones(128, 24))
            self.register_buffer("x7_odd_scale", torch.ones(128, 24))
            self.w2_odd = nn.Parameter(torch.zeros(4, 128, 128))
            self.w4_odd = nn.Parameter(torch.zeros(4, 128, 128))

    def forward(self, x2, x4, x7, x2_odd=None, x4_odd=None, x7_odd=None):
        n2 = x2 / self.x2_scale
        n4 = x4 / self.x4_scale
        n7 = x7 / self.x7_scale
        nat_parts = []
        for ell in range(5):
            sl = angular_slice(ell)
            d = (
                n7[:, :, sl]
                + torch.einsum("oc,ncm->nom", self.w2_nat[ell], n2[:, :, sl])
                + torch.einsum("oc,ncm->nom", self.w4_nat[ell], n4[:, :, sl])
            )
            nat_parts.append(d)
        f_nat = torch.cat(nat_parts, dim=2)

        if not self.use_odd or x7_odd is None:
            return f_nat, None

        o2 = x2_odd.float() / self.x2_odd_scale
        o4 = x4_odd.float() / self.x4_odd_scale
        o7 = x7_odd.float() / self.x7_odd_scale
        odd_parts = []
        for idx, ell in enumerate(range(1, 5)):
            sl = angular_slice_odd(ell)
            d = (
                o7[:, :, sl]
                + torch.einsum("oc,ncm->nom", self.w2_odd[idx], o2[:, :, sl])
                + torch.einsum("oc,ncm->nom", self.w4_odd[idx], o4[:, :, sl])
            )
            odd_parts.append(d)
        f_odd = torch.cat(odd_parts, dim=2)
        return f_nat, f_odd


class LearnedBondMoments(nn.Module):
    """8-Gaussian (0.75–3.75 Å) bond moments with a learned scalar projection."""

    def __init__(self, cutoff=4.0, n_radial=8, n_learned_scalars=6):
        super().__init__()
        self.cutoff = float(cutoff)
        self.n_radial = n_radial
        self.n_src = 2 + n_learned_scalars
        self.out_channels = n_radial * self.n_src
        self.register_buffer("centers", torch.linspace(0.75, cutoff - 0.25, n_radial))
        self.sigma = 0.35
        self.scalar_proj = nn.Sequential(
            nn.Linear(128, n_learned_scalars, bias=True),
            nn.LayerNorm(n_learned_scalars),
        )
        self.register_buffer("radial_l_scale", torch.ones(n_radial, 49))

    def forward(self, f_nat, z, edge, vec):
        center, neighbor = edge
        dist = vec.norm(dim=1)
        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        env = 0.5 * (1.0 + torch.cos(math.pi * (dist / self.cutoff).clamp(max=1.0)))
        env = env * (dist < self.cutoff).float()
        radial = torch.exp(
            -0.5 * ((dist[:, None] - self.centers[None, :]) / self.sigma) ** 2
        )
        radial = radial * env[:, None]

        deg = f_nat.new_ones(len(z)).index_add(0, center, env)
        inv_sqrt_deg = torch.rsqrt(deg)

        learned_s = self.scalar_proj(f_nat[:, :, 0])
        src = torch.cat(
            [
                f_nat.new_ones(len(neighbor), 1),
                z[neighbor, None].float() / 35.0,
                learned_s[neighbor],
            ],
            dim=1,
        )
        weights = (radial[:, :, None] * src[:, None, :]).flatten(1)
        out = f_nat.new_zeros(len(z), self.out_channels, 49).index_add_(
            0, center, weights[:, :, None] * sh[:, None, :]
        )
        out = out * inv_sqrt_deg[:, None, None]
        scale = (
            self.radial_l_scale[:, None, :]
            .expand(self.n_radial, self.n_src, 49)
            .reshape(self.out_channels, 49)
        )
        return out / scale


class AtomicBridge(nn.Module):
    """Multi-path Clebsch–Gordan bridge with dual-parity direct skips and decoupled gates."""

    def __init__(self, width=64, geom_channels=64, use_odd=True):
        super().__init__()
        self.width = width
        self.use_odd = use_odd

        self.register_buffer("outscale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer("cscale", torch.ones(3, 49))

        dims_nat = [128 + geom_channels] * 5 + [geom_channels] * 2
        self.left_nat = nn.ModuleList(nn.Linear(d, width, bias=False) for d in dims_nat)
        self.right_nat = nn.ModuleList(
            nn.Linear(dims_nat[ell], width, bias=False) for ell in range(1, 5)
        )
        if use_odd:
            self.odd_proj = nn.ModuleList(
                nn.Linear(128, width, bias=False) for _ in range(4)
            )

        self.embedding = nn.Embedding(100, 16)
        self.n_active = len(ACTIVE_INDICES)
        self.has_direct = {}
        direct_count = 0
        for idx in ACTIVE_INDICES:
            _, ell, p, _ = GROUPS[idx]
            is_nat = p == (-1) ** ell
            is_odd_direct = use_odd and (1 <= ell <= 4) and (p == -((-1) ** ell))
            if is_nat or is_odd_direct:
                self.has_direct[idx] = direct_count
                direct_count += 1
        self.n_direct = direct_count

        gate_dim = (self.n_active + self.n_direct) * width
        self.context = nn.Sequential(
            nn.Linear(width + 16, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64 + gate_dim),
        )

        self.high = nn.ModuleDict()
        self.direct = nn.ModuleDict()
        for idx in ACTIVE_INDICES:
            n, ell, p, _ = GROUPS[idx]
            pairs = MULTI_PAIRS[(ell, p)]
            self.high[str(idx)] = nn.Linear(len(pairs) * width, n, bias=False)
            for k, (a, b) in enumerate(pairs):
                self.register_buffer(
                    f"cg_{idx}_{k}",
                    o3.wigner_3j(a, b, ell) * math.sqrt(2 * ell + 1),
                )
            if idx in self.has_direct:
                self.direct[str(idx)] = nn.Linear(width, n, bias=False)

        self.log_group_scale = nn.Parameter(torch.zeros(len(GROUPS)))

    def forward(self, f_nat, f_odd, geometry, z):
        n_atoms = len(z)
        left_nat = []
        for ell in range(7):
            sl = angular_slice(ell)
            inp = geometry[:, :, sl]
            if ell <= 4:
                inp = torch.cat([f_nat[:, :, sl], inp], dim=1)
            inp = soft_guard(inp, limit=20.0)
            left_nat.append(project(self.left_nat[ell], inp))

        right_nat = {}
        for ell in range(1, 5):
            sl = angular_slice(ell)
            inp = torch.cat([f_nat[:, :, sl], geometry[:, :, sl]], dim=1)
            inp = soft_guard(inp, limit=20.0)
            right_nat[ell] = project(self.right_nat[ell - 1], inp)

        odd_feats = {}
        if self.use_odd and f_odd is not None:
            for ell in range(1, 5):
                inp = soft_guard(f_odd[:, :, angular_slice_odd(ell)], limit=20.0)
                odd_feats[ell] = project(self.odd_proj[ell - 1], inp)

        env = self.context(
            torch.cat([left_nat[0].squeeze(-1), self.embedding(z)], dim=1)
        )
        scalar_shift = env[:, :64, None]
        raw_gates = env[:, 64:].reshape(
            n_atoms, self.n_active + self.n_direct, self.width, 1
        )
        all_gates = 1.0 + 2.0 * torch.tanh(raw_gates * 0.5)
        high_gates = all_gates[:, : self.n_active]
        direct_gates = all_gates[:, self.n_active :]

        pieces = []
        active_pos = 0
        for idx, (n, ell, p, sl) in enumerate(GROUPS):
            if ell == 0 and p == -1:
                pieces.append(f_nat.new_zeros(n_atoms, n))
                continue

            pairs = MULTI_PAIRS[(ell, p)]
            g_high = high_gates[:, active_pos]
            active_pos += 1

            coupled = torch.cat(
                [
                    couple(
                        left_nat[a], right_nat[b], getattr(self, f"cg_{idx}_{k}")
                    )
                    * g_high
                    for k, (a, b) in enumerate(pairs)
                ],
                dim=1,
            )
            out = project(self.high[str(idx)], coupled)

            if idx in self.has_direct:
                g_dir = direct_gates[:, self.has_direct[idx]]
                skip = (
                    left_nat[ell] * g_dir
                    if p == (-1) ** ell
                    else odd_feats[ell] * g_dir
                )
                out = out + project(self.direct[str(idx)], skip)

            if ell == 0 and p == 1:
                out = out + scalar_shift

            scale_mult = torch.exp(self.log_group_scale[idx].clamp(-2.0, 2.0))
            pieces.append((out.flatten(1) * scale_mult) * self.outscale[sl])

        hidden = torch.cat(pieces, dim=1)
        return torch.cat([hidden[:, :64] + self.centers[z], hidden[:, 64:]], dim=1)


class NeighborCorrection(nn.Module):
    """4 Å residual neighbor update with 8 Bessel RBFs and non-saturating asinh scaling."""

    def __init__(self, cutoff=4.0, n_rbf=8, channels=16):
        super().__init__()
        self.cutoff = float(cutoff)
        self.channels = channels
        self.register_buffer("scale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer(
            "freqs", torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff)
        )

        self.node = nn.Sequential(
            nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU()
        )
        self.radial = nn.Sequential(
            nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, channels)
        )
        self.direction = nn.Linear(48, 7 * channels)
        self.gate = nn.Linear(48, len(ACTIVE_INDICES) * channels)

        self.value = nn.ModuleDict()
        self.project = nn.ModuleDict()
        for idx in ACTIVE_INDICES:
            n = GROUPS[idx][0]
            self.value[str(idx)] = nn.Linear(n, channels, bias=False)
            self.project[str(idx)] = nn.Linear(channels, n, bias=False)

    def forward(self, hidden, z, edge, vec):
        center, neighbor = edge
        n_atoms = len(z)

        raw_scalar = (hidden[:, :64] - self.centers[z]) / self.scale[:64]
        scalar = 3.0 * torch.asinh(raw_scalar / 3.0)
        context = self.node(scalar)

        dist = vec.norm(dim=1)
        env = 0.5 * (1.0 + torch.cos(math.pi * (dist / self.cutoff).clamp(max=1.0)))
        env = env * (dist < self.cutoff).float()
        rbf = torch.sin(dist[:, None] * self.freqs[None, :]) * env[:, None]
        radial = self.radial(rbf)

        norm = hidden.new_ones(n_atoms).index_add(0, center, env)
        edge_weight = (env / norm[center])[:, None] * radial

        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        direction = self.direction(context).reshape(n_atoms, 7, self.channels)
        gates = 1.0 + 2.0 * torch.tanh(
            self.gate(context).reshape(n_atoms, len(ACTIVE_INDICES), self.channels)
            * 0.5
        )

        pieces = []
        active_pos = 0
        for idx, (n, ell, p, sl) in enumerate(GROUPS):
            if ell == 0 and p == -1:
                pieces.append(hidden.new_zeros(n_atoms, n))
                continue
            if idx == 0:
                group = scalar[:, :, None]
            else:
                group = (hidden[:, sl] / self.scale[sl]).reshape(
                    n_atoms, n, 2 * ell + 1
                )
            val = project(self.value[str(idx)], group)[neighbor]
            if p == (-1) ** ell:
                val = (
                    val
                    + direction[neighbor, ell, :, None]
                    * sh[:, None, angular_slice(ell)]
                )
            msg = edge_weight[:, :, None] * val
            agg = hidden.new_zeros(n_atoms, self.channels, 2 * ell + 1).index_add(
                0, center, msg
            )
            g = gates[:, active_pos, :, None]
            active_pos += 1
            pieces.append(
                project(self.project[str(idx)], agg * g).flatten(1) * self.scale[sl]
            )

        return hidden + torch.cat(pieces, dim=1)


class DualParityBridge(nn.Module):
    """Complete v2.0.0 bridge connecting dual-parity EqV3 layers to EdenGNN-Uni."""

    def __init__(self, width=64, use_odd=True, cutoff=4.0):
        super().__init__()
        self.use_odd = use_odd
        self.readout = NormalizedDualLayerReadout(use_odd=use_odd)
        self.moments = LearnedBondMoments(cutoff=cutoff, n_radial=8, n_learned_scalars=6)
        self.bridge = AtomicBridge(
            width=width, geom_channels=self.moments.out_channels, use_odd=use_odd
        )
        self.branch = NeighborCorrection(cutoff=cutoff, n_rbf=8, channels=16)

    def forward(self, x2, x4, x7, x2_odd, x4_odd, x7_odd, z, edge, vec):
        f_nat, f_odd = self.readout(x2, x4, x7, x2_odd, x4_odd, x7_odd)
        geom = self.moments(f_nat, z, edge, vec)
        base_h = self.bridge(f_nat, f_odd, geom, z)
        return self.branch(base_h, z, edge, vec)
