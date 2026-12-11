"""Evaluate the student on a periodic FFT grid using the published probe convention."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from torch import nn
from torch_geometric.data import Data
from vesin import NeighborList

from .attnres import AttnResBridge, summarize_depth_attention
from .bridge import DualParityBridge
from .encoder import Encoder, MODEL_SHA256, resolve_device, verify_weights

DATA = Path(__file__).parent / "data"
WEIGHTS = DATA / "pxd-bridge-eqv3-edengnn-v2.0.0.pt"


class DensityDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        from edengnn.model.model import EfficientDensity

        native = EfficientDensity(OmegaConf.load(DATA / "eden-readout.yaml"))
        self.one_hot = native.representation.one_hot
        self.spharm_edges = native.representation.spharm_edges
        self.radial_basis = native.representation.radial_basis
        self.last = native.representation.convnet[-1]
        self.probe = native.probe

    def coefficients(self, hidden, z, pos, edge, vec):
        center, neighbor = edge
        cartesian = vec[:, [2, 0, 1]]
        shift = cartesian - (pos[neighbor] - pos[center])
        graph = Data(
            z=z, pos=pos, nbr_shift=shift, edge_index=edge, edge_vec_atoms=cartesian
        )
        self.one_hot(graph)
        self.spharm_edges(graph)
        self.radial_basis(graph)
        graph.node_features = hidden
        self.last(graph)
        self.probe.conv_to_output_node(graph)
        return self.probe.reshape_irreps(graph.node_charge)

    def field(self, coeff, species, points, sites, vectors, count):
        values = coeff.new_zeros(count)
        for start in range(0, len(vectors), 8192):
            sl = slice(start, start + 8192)
            vec, atoms = vectors[sl], sites[sl]
            angular = self.probe.spharm_edges_probe(vec)
            radial = self.probe.radial_basis_probe(vec.norm(dim=-1))
            channels = self.probe.edge_net(torch.cat([radial, species[atoms]], dim=1))
            radial_angular = (
                channels.reshape(-1, 3, 7)[:, :, self.probe.l_index]
                * angular[:, None, :]
            )
            values.index_add_(
                0, points[sl], (coeff[atoms] * radial_angular).sum((1, 2))
            )
        return values


class ProbeGrid:
    def __init__(self, atoms, shape):
        # Eden centers the 4 Å search sphere at the nearest mesh site, then
        # corrects the displacement to the true atom before evaluating the basis.
        self.shape = np.asarray(shape, dtype=int)
        cell = atoms.cell.array
        self.grid = cell / self.shape[:, None]
        anchors = np.rint((atoms.positions @ np.linalg.inv(cell)) * self.shape).astype(
            int
        )
        self.residual = atoms.positions.astype("float32") - anchors.astype(
            "float32"
        ) @ self.grid.astype("float32")
        extent = 1 + np.ceil(4 * np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(
            int
        )
        shifts = np.array(list(product(*(range(-n, n + 1) for n in extent))))
        self.images = (anchors[None] + shifts[:, None] * self.shape).reshape(-1, 3)
        self.sites = np.tile(np.arange(len(atoms)), len(shifts))
        self.tree = cKDTree(self.images @ self.grid)

    def neighbors(self, ijk):
        q = ijk @ self.grid
        pairs = cKDTree(q).sparse_distance_matrix(
            self.tree, 4.00001, output_type="ndarray"
        )
        points, images = pairs["i"], pairs["j"]
        delta = (ijk[points] - self.images[images]) @ self.grid
        keep = (delta**2).sum(axis=1) <= 16.0
        atoms = self.sites[images[keep]]
        vectors = (delta[keep].astype("float32") - self.residual[atoms])[:, [1, 2, 0]]
        return points[keep].copy(), atoms, vectors.copy()


def prepare_atoms(atoms):
    """Validate and wrap an ASE Atoms object into the unit cell."""
    if (
        not len(atoms)
        or not atoms.pbc.all()
        or atoms.cell.rank != 3
        or abs(np.linalg.det(atoms.cell)) < 1e-10
    ):
        raise ValueError(
            "Supply a nonempty structure in a three-dimensional periodic cell"
        )
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise ValueError("Nonfinite atomic positions or cell")
    if atoms.numbers.min() < 1 or atoms.numbers.max() >= 100:
        raise ValueError(
            "Atomic numbers must be in the decoder's 1–99 embedding range"
        )
    atoms = atoms.copy()
    scaled = atoms.get_scaled_positions(wrap=False)
    if (scaled < -1e-8).any() or (scaled >= 1 + 1e-8).any():
        atoms.wrap(eps=0)
    return atoms


def build_graph_inputs(atoms, device):
    """Build the 4 Å periodic neighbor graph tensors expected by bridge and decoder."""
    indices, vectors = NeighborList(cutoff=4.0, full_list=True).compute(
        points=atoms.positions, box=atoms.cell.array, periodic=True, quantities="PD"
    )
    edge = torch.as_tensor(indices.T.copy(), dtype=torch.long, device=device)
    vec = torch.as_tensor(
        vectors[:, [1, 2, 0]].copy(), dtype=torch.float32, device=device
    )
    z = torch.as_tensor(atoms.numbers.copy(), dtype=torch.long, device=device)
    pos = torch.as_tensor(atoms.positions, dtype=torch.float32, device=device)
    return z, pos, edge, vec


def build_bridge_decoder_from_config(cfg):
    """Instantiate an uninitialized bridge (DualParityBridge or AttnResBridge) and DensityDecoder from config."""
    if cfg.get("arch") == "AttnResXBridge":
        bridge = AttnResBridge(
            width=cfg["width"],
            use_odd=cfg.get("use_odd", True),
            cutoff=4.0,
            num_layers=cfg.get("num_layers", 7),
            key_dim=cfg.get("key_dim", 64),
            num_heads=cfg.get("num_heads", 4),
            adapter_rank=cfg.get("adapter_rank", 8),
        )
    else:
        bridge = DualParityBridge(
            width=cfg["width"], use_odd=cfg["use_odd"], cutoff=4.0
        )
    decoder = DensityDecoder()
    return bridge, decoder


def load_bridge_decoder(weights=None, device="cpu"):
    """Load DualParityBridge (or AttnResBridge) and DensityDecoder from bundled or custom weights."""
    device = resolve_device(device)
    if weights is None:
        verify_weights(WEIGHTS, MODEL_SHA256)
        ckpt_path = WEIGHTS
    else:
        ckpt_path = Path(weights)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for key in ("bridge", "student", "config"):
        if key not in state:
            raise ValueError(f"Checkpoint {ckpt_path} is missing required key '{key}'")
    cfg = state["config"]
    bridge, decoder = build_bridge_decoder_from_config(cfg)
    bridge.load_state_dict(state["bridge"], strict=True)
    decoder.load_state_dict(state["student"], strict=True)
    bridge.to(device)
    decoder.to(device)
    return bridge, decoder, cfg, state


class Predictor:
    def __init__(self, eqv3_checkpoint, device="cpu", weights=None):
        self.device = resolve_device(device)
        self.encoder = Encoder(eqv3_checkpoint, self.device)
        self.bridge, self.decoder, self.config, _ = load_bridge_decoder(
            weights=weights, device=self.device
        )
        self.bridge.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)
        self.is_attnres = isinstance(self.bridge, AttnResBridge)

    @torch.no_grad()
    def probe_attention(self, atoms):
        """Return per-atom and summarized (9, 7) depth-attention weights for an AttnRes checkpoint."""
        if not self.is_attnres:
            raise ValueError("probe_attention requires an AttnResBridge checkpoint")
        atoms = prepare_atoms(atoms)
        x_even, x_odd = self.encoder.extract_all_depths(atoms)
        z, _, edge, vec = build_graph_inputs(atoms, self.device)
        _, attn = self.bridge(x_even, x_odd, z, edge, vec, return_attn=True)
        out = summarize_depth_attention(attn)
        out["alpha_nat"] = attn["alpha_nat"].cpu().numpy()
        if attn.get("alpha_odd") is not None:
            out["alpha_odd"] = attn["alpha_odd"].cpu().numpy()
        return out

    @torch.no_grad()
    def predict(self, atoms, shape, chunk_size=2048):
        shape = np.asarray(shape)
        if (
            shape.shape != (3,)
            or not np.issubdtype(shape.dtype, np.integer)
            or (shape <= 0).any()
            or chunk_size <= 0
        ):
            raise ValueError(
                "Supply three positive integer grid dimensions and a positive chunk size"
            )
        atoms = prepare_atoms(atoms)
        z, pos, edge, vec = build_graph_inputs(atoms, self.device)
        if self.is_attnres:
            x_even, x_odd = self.encoder.extract_all_depths(atoms)
            hidden = self.bridge(x_even, x_odd, z, edge, vec)
        else:
            (x2, x4, x7), (x2_odd, x4_odd, x7_odd) = self.encoder(atoms)
            hidden = self.bridge(x2, x4, x7, x2_odd, x4_odd, x7_odd, z, edge, vec)
        coeff = self.decoder.coefficients(hidden, z, pos, edge, vec)
        species = self.decoder.probe.z_net(
            nn.functional.one_hot(z, num_classes=100).float()
        )
        probes = ProbeGrid(atoms, shape)
        density = np.empty(tuple(shape), dtype=np.float32)
        for start in range(0, density.size, chunk_size):
            stop = min(start + chunk_size, density.size)
            ijk = np.column_stack(np.unravel_index(np.arange(start, stop), shape))
            pairs = [
                torch.as_tensor(v, device=self.device) for v in probes.neighbors(ijk)
            ]
            density.flat[start:stop] = (
                self.decoder.field(coeff, species, *pairs, stop - start).cpu().numpy()
            )
        return density
