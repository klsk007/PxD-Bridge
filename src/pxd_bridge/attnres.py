"""Full-depth (7-block) O(3)-equivariant Attention-Residual attribution probe for PxD-Bridge.

Replaces the fixed 3-layer B7-anchored readout (`NormalizedDualLayerReadout`) with
`EquivariantAttnResReadout` across all seven frozen EqV3 OMat-G blocks (B1..B6 + final norm B7):
  - Strictly O(3)-invariant (`0e`) per-depth keys built from `ell=0` scalars and smooth
    degreewise RMS norms `sqrt(||x_ell||^2 + eps) - sqrt(eps)` preserving zero-norm symmetry
    at high-symmetry Wyckoff sites.
  - Per-atom, per-angular-degree, multi-head softmax depth weights `alpha_{i, ell, h, d}`
    computed separately for natural parity (`0e..4e`) and unnatural parity (`1e..4o`).
  - Zero-initialized queries and low-rank equivariant value adapters so step 0 starts at an
    exact `1/7` uniform average across B1..B7.
"""

import math
import numpy as np
import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3
from torch import nn

from .bridge import (
    ACTIVE_INDICES,
    GROUPS,
    IRREPS,
    AtomicBridge,
    LearnedBondMoments,
    NeighborCorrection,
    angular_slice,
    angular_slice_odd,
)

_IRREPS_OBJ = o3.Irreps(IRREPS)
IRREP_LABELS = ("0e", "1o", "2e", "3o", "4e", "1e", "2o", "3e", "4o")


class RMSNormNoBias(nn.Module):
    """Mean-free RMSNorm preserving zero-norm symmetry at high-symmetry crystal sites."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
            * self.weight
        )


class EquivariantAttnResReadout(nn.Module):
    """Full-depth (L=7) O(3)-equivariant Attention-Residual readout over EqV3 blocks."""

    def __init__(
        self,
        num_layers=7,
        channels=128,
        use_odd=True,
        key_dim=64,
        num_heads=4,
        adapter_rank=8,
        norm_eps=1e-4,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.num_layers = num_layers
        self.channels = channels
        self.use_odd = use_odd
        self.key_dim = key_dim
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.adapter_rank = adapter_rank
        self.norm_eps = norm_eps

        self.register_buffer("even_scale", torch.ones(num_layers, channels, 25))
        if use_odd:
            self.register_buffer("odd_scale", torch.ones(num_layers, channels, 24))

        # Strictly O(3)-invariant (0e) key encoder per depth
        self.key_scalar_ln = nn.LayerNorm(channels)
        self.key_scalar_proj = nn.Linear(channels, key_dim, bias=False)
        self.key_nat_norm_rms = RMSNormNoBias(4 * channels)
        self.key_nat_norm_proj = nn.Linear(4 * channels, key_dim, bias=False)
        if use_odd:
            self.key_odd_norm_rms = RMSNormNoBias(4 * channels)
            self.key_odd_norm_proj = nn.Linear(4 * channels, key_dim, bias=False)
        self.depth_emb = nn.Parameter(torch.zeros(num_layers, key_dim))
        self.key_out_rms = RMSNormNoBias(key_dim)

        # Atom-conditioned + pseudo-query generators (zero-initialized for step-0 uniform 1/7)
        self.query_ln = nn.LayerNorm(channels)
        self.query_bottleneck = nn.Sequential(
            nn.Linear(channels, 32),
            nn.SiLU(),
        )
        self.pseudo_q_nat = nn.Parameter(torch.zeros(5, num_heads, key_dim))
        self.q_proj_nat = nn.Linear(32, 5 * num_heads * key_dim, bias=False)
        nn.init.zeros_(self.q_proj_nat.weight)
        self.depth_bias_nat = nn.Parameter(torch.zeros(5, num_heads, num_layers))

        self.val_a_nat = nn.Parameter(
            torch.randn(num_layers, 5, adapter_rank, channels) / math.sqrt(channels)
        )
        self.val_b_nat = nn.Parameter(
            torch.zeros(num_layers, 5, channels, adapter_rank)
        )
        self.out_mix_nat = nn.Parameter(torch.zeros(5, channels, channels))

        if use_odd:
            self.pseudo_q_odd = nn.Parameter(torch.zeros(4, num_heads, key_dim))
            self.q_proj_odd = nn.Linear(32, 4 * num_heads * key_dim, bias=False)
            nn.init.zeros_(self.q_proj_odd.weight)
            self.depth_bias_odd = nn.Parameter(torch.zeros(4, num_heads, num_layers))
            self.val_a_odd = nn.Parameter(
                torch.randn(num_layers, 4, adapter_rank, channels) / math.sqrt(channels)
            )
            self.val_b_odd = nn.Parameter(
                torch.zeros(num_layers, 4, channels, adapter_rank)
            )
            self.out_mix_odd = nn.Parameter(torch.zeros(4, channels, channels))

    def _smooth_degree_norms(self, tensor, start_l, n_degrees, slice_fn):
        eps = self.norm_eps
        sqrt_eps = math.sqrt(eps)
        norms = []
        for idx in range(n_degrees):
            ell = start_l + idx
            sl = slice_fn(ell)
            r = torch.sqrt(tensor[..., sl].square().mean(dim=-1) + eps) - sqrt_eps
            norms.append(r)
        return torch.cat(norms, dim=-1)

    def forward(self, x_even, x_odd=None, return_attn=False):
        n_atoms = x_even.shape[0]
        n_even = x_even.float() / self.even_scale.unsqueeze(0)
        n_odd = (
            x_odd.float() / self.odd_scale.unsqueeze(0)
            if (self.use_odd and x_odd is not None)
            else None
        )

        s0 = self.key_scalar_ln(n_even[..., 0])
        k = self.key_scalar_proj(s0)
        r_nat = self._smooth_degree_norms(n_even, 1, 4, angular_slice)
        k = k + self.key_nat_norm_proj(self.key_nat_norm_rms(r_nat))
        if n_odd is not None:
            r_odd = self._smooth_degree_norms(n_odd, 1, 4, angular_slice_odd)
            k = k + self.key_odd_norm_proj(self.key_odd_norm_rms(r_odd))
        k = self.key_out_rms(k + self.depth_emb.unsqueeze(0))

        q_ctx = self.query_bottleneck(self.query_ln(n_even[:, -1, :, 0]))
        scale = 1.0 / math.sqrt(self.key_dim)

        q_nat = self.pseudo_q_nat.unsqueeze(0) + self.q_proj_nat(q_ctx).reshape(
            n_atoms, 5, self.num_heads, self.key_dim
        )
        logits_nat = (
            torch.einsum("nphd,nkd->nphk", q_nat, k) * scale
            + self.depth_bias_nat.unsqueeze(0)
        )
        alpha_nat = torch.softmax(logits_nat, dim=-1)  # (N, 5, H, L)

        nat_parts = []
        for ell in range(5):
            sl = angular_slice(ell)
            v = n_even[:, :, :, sl]
            mid = torch.einsum("krc,nkcm->nkrm", self.val_a_nat[:, ell], v)
            v = v + torch.einsum("kcr,nkrm->nkcm", self.val_b_nat[:, ell], mid)
            v_h = v.reshape(n_atoms, self.num_layers, self.num_heads, self.head_dim, -1)
            agg = torch.einsum("nhk,nkhdm->nhdm", alpha_nat[:, ell], v_h).reshape(
                n_atoms, self.channels, -1
            )
            agg = agg + torch.einsum("oc,ncm->nom", self.out_mix_nat[ell], agg)
            nat_parts.append(agg)
        f_nat = torch.cat(nat_parts, dim=2)

        if n_odd is None:
            if return_attn:
                return f_nat, None, dict(alpha_nat=alpha_nat, alpha_odd=None)
            return f_nat, None

        q_odd = self.pseudo_q_odd.unsqueeze(0) + self.q_proj_odd(q_ctx).reshape(
            n_atoms, 4, self.num_heads, self.key_dim
        )
        logits_odd = (
            torch.einsum("nphd,nkd->nphk", q_odd, k) * scale
            + self.depth_bias_odd.unsqueeze(0)
        )
        alpha_odd = torch.softmax(logits_odd, dim=-1)  # (N, 4, H, L)

        odd_parts = []
        for idx, ell in enumerate(range(1, 5)):
            sl = angular_slice_odd(ell)
            v = n_odd[:, :, :, sl]
            mid = torch.einsum("krc,nkcm->nkrm", self.val_a_odd[:, idx], v)
            v = v + torch.einsum("kcr,nkrm->nkcm", self.val_b_odd[:, idx], mid)
            v_h = v.reshape(n_atoms, self.num_layers, self.num_heads, self.head_dim, -1)
            agg = torch.einsum("nhk,nkhdm->nhdm", alpha_odd[:, idx], v_h).reshape(
                n_atoms, self.channels, -1
            )
            agg = agg + torch.einsum("oc,ncm->nom", self.out_mix_odd[idx], agg)
            odd_parts.append(agg)
        f_odd = torch.cat(odd_parts, dim=2)

        if return_attn:
            return f_nat, f_odd, dict(alpha_nat=alpha_nat, alpha_odd=alpha_odd)
        return f_nat, f_odd


class AttnResBridge(nn.Module):
    """Full-depth O(3)-equivariant AttnRes bridge connecting all 7 EqV3 blocks to EdenGNN-Uni."""

    def __init__(
        self,
        width=64,
        use_odd=True,
        cutoff=4.0,
        num_layers=7,
        key_dim=64,
        num_heads=4,
        adapter_rank=8,
    ):
        super().__init__()
        self.use_odd = use_odd
        self.num_layers = num_layers
        self.readout = EquivariantAttnResReadout(
            num_layers=num_layers,
            channels=128,
            use_odd=use_odd,
            key_dim=key_dim,
            num_heads=num_heads,
            adapter_rank=adapter_rank,
        )
        self.moments = LearnedBondMoments(cutoff=cutoff, n_radial=8, n_learned_scalars=6)
        self.bridge = AtomicBridge(
            width=width, geom_channels=self.moments.out_channels, use_odd=use_odd
        )
        self.branch = NeighborCorrection(cutoff=cutoff, n_rbf=8, channels=16)

    def forward(self, x_even, x_odd=None, z=None, edge=None, vec=None, return_attn=False):
        # Support both explicit tensor arguments and dict batches from training scripts
        if isinstance(x_even, dict):
            batch = x_even
            x_even = batch["x_even"]
            x_odd = batch.get("x_odd")
            z = batch["z"]
            edge = batch["edge"]
            vec = batch["vec"]

        if return_attn:
            f_nat, f_odd, attn = self.readout(x_even, x_odd, return_attn=True)
        else:
            f_nat, f_odd = self.readout(x_even, x_odd, return_attn=False)
        geom = self.moments(f_nat, z, edge, vec)
        base_h = self.bridge(f_nat, f_odd, geom, z)
        out = self.branch(base_h, z, edge, vec)
        if return_attn:
            return out, attn
        return out


# Backward-compatible alias matching checkpoint config['arch'] == 'AttnResXBridge'
AttnResXBridge = AttnResBridge


def summarize_depth_attention(attn):
    """Aggregate per-atom multi-head attention tensors into a (9, 7) irrep x depth matrix.

    Rows follow `IRREP_LABELS`: ('0e', '1o', '2e', '3o', '4e', '1e', '2o', '3e', '4o').
    """
    nat = attn["alpha_nat"].detach().cpu().mean(dim=(0, 2)).numpy()  # (5, L)
    if attn.get("alpha_odd") is None:
        return dict(irrep_labels=IRREP_LABELS[:5], matrix=nat, nat_mean_by_ell=nat.tolist())
    odd = attn["alpha_odd"].detach().cpu().mean(dim=(0, 2)).numpy()  # (4, L)
    mat = np.vstack([nat, odd])
    return dict(
        irrep_labels=IRREP_LABELS,
        matrix=mat,
        nat_mean_by_ell=nat.tolist(),
        odd_mean_by_ell=odd.tolist(),
    )


def run_equivariance_and_stability_test():
    """Verify exact O(3) rotation/inversion/permutation equivariance, alpha invariance, and zero-norm grads."""
    torch.manual_seed(42)
    model = AttnResBridge(width=64, use_odd=True, num_layers=7).eval()
    with torch.no_grad():
        model.readout.depth_emb.normal_(0, 0.2)
        model.readout.pseudo_q_nat.normal_(0, 0.2)
        model.readout.q_proj_nat.weight.normal_(0, 0.2)
        model.readout.depth_bias_nat.normal_(0, 0.2)
        model.readout.val_b_nat.normal_(0, 0.05)
        model.readout.out_mix_nat.normal_(0, 0.05)
        model.readout.pseudo_q_odd.normal_(0, 0.2)
        model.readout.q_proj_odd.weight.normal_(0, 0.2)
        model.readout.depth_bias_odd.normal_(0, 0.2)
        model.readout.val_b_odd.normal_(0, 0.05)
        model.readout.out_mix_odd.normal_(0, 0.05)
        model.bridge.embedding.weight.normal_(0, 0.1)
        for proj in model.branch.project.values():
            proj.weight.normal_(0, 0.05)

    n = 6
    L = 7
    z = torch.tensor([14, 8, 26, 16, 42, 8], dtype=torch.long)
    src, dst, vecs = [], [], []
    pos = torch.randn(n, 3) * 1.5
    for i in range(n):
        for j in range(n):
            if i != j:
                v = pos[j] - pos[i]
                if v.norm() < 3.9:
                    src.append(i)
                    dst.append(j)
                    vecs.append(v)
    edge = torch.tensor([src, dst], dtype=torch.long)
    vec = torch.stack(vecs, dim=0)

    x_even = torch.randn(n, L, 128, 25)
    x_odd = torch.randn(n, L, 128, 24)

    with torch.no_grad():
        h0, a0 = model(x_even, x_odd, z, edge, vec, return_attn=True)
        R = o3.rand_matrix()

        def rot_nat(t):
            return torch.cat(
                [
                    t[..., angular_slice(l)]
                    @ o3.Irrep(l, (-1) ** l).D_from_matrix(R).T
                    for l in range(5)
                ],
                dim=-1,
            )

        def rot_odd(t):
            return torch.cat(
                [
                    t[..., angular_slice_odd(l)]
                    @ o3.Irrep(l, -((-1) ** l)).D_from_matrix(R).T
                    for l in range(1, 5)
                ],
                dim=-1,
            )

        h_rot, a_rot = model(
            rot_nat(x_even), rot_odd(x_odd), z, edge, vec @ R.T, return_attn=True
        )
        D_out = _IRREPS_OBJ.D_from_matrix(R)
        err_rot = (h_rot - h0 @ D_out.T).norm() / h0.norm()
        alpha_rot_err = max(
            (a_rot["alpha_nat"] - a0["alpha_nat"]).abs().max().item(),
            (a_rot["alpha_odd"] - a0["alpha_odd"]).abs().max().item(),
        )

        sign_nat = torch.tensor(
            [(-1) ** l for l in range(5) for _ in range(2 * l + 1)], dtype=torch.float32
        )
        sign_odd = torch.tensor(
            [-((-1) ** l) for l in range(1, 5) for _ in range(2 * l + 1)],
            dtype=torch.float32,
        )
        h_inv, a_inv = model(
            x_even * sign_nat, x_odd * sign_odd, z, edge, -vec, return_attn=True
        )
        D_inv = _IRREPS_OBJ.D_from_matrix(-torch.eye(3))
        err_inv = (h_inv - h0 @ D_inv.T).norm() / h0.norm()
        alpha_inv_err = max(
            (a_inv["alpha_nat"] - a0["alpha_nat"]).abs().max().item(),
            (a_inv["alpha_odd"] - a0["alpha_odd"]).abs().max().item(),
        )

        perm = torch.tensor([3, 0, 5, 1, 4, 2])
        inv_perm = torch.argsort(perm)
        h_perm, _ = model(
            x_even[perm], x_odd[perm], z[perm], inv_perm[edge], vec, return_attn=True
        )
        err_perm = (h_perm - h0[perm]).norm() / h0.norm()
        zero_0o = h0[:, GROUPS[1][3]].abs().max().item()

    model.train()
    xe_sym = torch.zeros(n, L, 128, 25, requires_grad=True)
    xo_sym = torch.zeros(n, L, 128, 24, requires_grad=True)
    with torch.no_grad():
        xe_sym[..., 0].normal_(0, 1.0)
    h_sym = model(xe_sym, xo_sym, z, edge, vec)
    h_sym.square().mean().backward()
    assert torch.isfinite(h_sym).all()
    assert torch.isfinite(xe_sym.grad).all() and torch.isfinite(xo_sym.grad).all()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite param grad: {name}"

    assert err_rot < 1e-5 and err_inv < 1e-5 and err_perm < 1e-6
    assert alpha_rot_err < 1e-5 and alpha_inv_err < 1e-5 and zero_0o == 0.0
    return dict(
        err_rot=float(err_rot),
        err_inv=float(err_inv),
        err_perm=float(err_perm),
        alpha_rot_err=float(alpha_rot_err),
        alpha_inv_err=float(alpha_inv_err),
        readout_params=sum(p.numel() for p in model.readout.parameters()),
        bridge_params=sum(p.numel() for p in model.parameters()),
    )


if __name__ == "__main__":
    stats = run_equivariance_and_stability_test()
    print("AttnResBridge PASSED ALL O(3) + HIGH-SYMMETRY GRAD TESTS:", stats)
