"""Few-shot and domain fine-tuning of PxD-Bridge on VASP CHGCAR(.gz) targets.

Keeps the upstream EqV3 OMat-G encoder frozen, caches its dual-parity features once per
structure, and adapts DualParityBridge (and optionally DensityDecoder) using hybrid
uniform + |delta_rho|-importance voxel sampling with L2-SP anchor regularization toward
the pretrained v2.0.0 checkpoint.
"""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import __version__
from .density import (
    ProbeGrid,
    build_graph_inputs,
    load_bridge_decoder,
    prepare_atoms,
)
from .encoder import OMAT_SHA256, Encoder, resolve_device
from .sad import compute_sad_from_potcar, read_chgcar, read_chgcar_header, read_reference_sad


@dataclass
class SampleSpec:
    name: str
    chgcar: Path
    sad_chgcar: Path | None = None
    potcar: Path | None = None
    split: str = "auto"  # "train", "val", or "auto"


@dataclass
class FinetuneConfig:
    eqv3: Path
    output: Path
    samples: list[SampleSpec]
    weights: Path | None = None
    scope: str = "bridge"  # "bridge", "joint", or "decoder"
    epochs: int = 40
    steps_per_epoch: int = 0  # 0 -> len(train_samples) * passes_per_epoch
    passes_per_epoch: int = 4
    probes_per_step: int = 1024
    val_probes: int = 8192
    importance_fraction: float = 0.5
    val_fraction: float = 0.1
    val_mode: str = "auto"  # "auto", "structures", or "voxels"
    lr: float = 1e-4
    decoder_lr: float = 1.5e-5
    weight_decay: float = 0.0
    anchor_weight: float = 1e-2
    rmse_weight: float = 0.25
    neutrality_weight: float = 0.1
    grad_accum: int = 0  # 0 -> auto min(8, len(train_samples))
    grad_clip: float = 1.0
    warmup_steps: int = -1  # <0 -> legacy auto min(max(1, total_opt_steps // 10), 20)
    feature_cache_dir: Path | None = None
    replay_samples: list[SampleSpec] | None = None
    replay_ratio: float = 0.3
    seed: int = 42
    device: str = "cuda"
    eval_every: int = 1
    full_grid_eval: bool = True
    metrics_out: Path | None = None


def _geometry_cache_key(atoms) -> str:
    """Deterministic SHA-256 prefix over wrapped atomic numbers, positions, and cell."""
    scaled = atoms.get_scaled_positions(wrap=False)
    if (scaled < -1e-7).any() or (scaled >= 1.0 - 1e-7).any():
        atoms_c = atoms.copy()
        atoms_c.wrap(eps=1e-7)
        pos = atoms_c.positions
    else:
        pos = atoms.positions
    pos_r = np.round(pos, 6) + 0.0
    cell_r = np.round(atoms.cell.array, 6) + 0.0
    h = hashlib.sha256()
    h.update(OMAT_SHA256.encode("ascii"))
    h.update(np.ascontiguousarray(atoms.numbers, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(pos_r, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(cell_r, dtype=np.float64).tobytes())
    return h.hexdigest()[:24]


def _select_stratified_replay(
    replay_samples: list["_CachedSample"], count: int, rng: np.random.Generator
) -> list[int]:
    """Select `count` replay indices prioritizing full element coverage before uniform fill."""
    n = len(replay_samples)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return rng.permutation(n).tolist()

    by_elem: dict[int, list[int]] = {}
    for idx, s in enumerate(replay_samples):
        for z_val in s.unique_elements:
            by_elem.setdefault(z_val, []).append(idx)

    # Cover rarest elements first so cold elements are never dropped during continual replay.
    elem_order = sorted(by_elem.keys(), key=lambda z_val: (len(by_elem[z_val]), float(rng.random())))
    chosen: set[int] = set()
    for z_val in elem_order:
        if len(chosen) >= count:
            break
        cands = by_elem[z_val]
        if any(i in chosen for i in cands):
            continue
        chosen.add(int(cands[int(rng.integers(0, len(cands)))]))

    if len(chosen) < count:
        remaining = [i for i in range(n) if i not in chosen]
        extra = rng.choice(remaining, size=count - len(chosen), replace=False).tolist()
        chosen.update(int(i) for i in extra)

    out = list(chosen)
    rng.shuffle(out)
    return out


def _disambiguate_specs(specs: list[SampleSpec]) -> list[SampleSpec]:
    """Ensure every SampleSpec in `specs` has a unique `.name` so per-sample dicts never collide."""
    from collections import Counter

    counts = Counter(s.name for s in specs)
    if all(v <= 1 for v in counts.values()):
        return list(specs)

    step1: list[SampleSpec] = []
    for s in specs:
        if counts[s.name] > 1:
            gp = s.chgcar.parent.parent.name
            cand = f"{gp}/{s.name}" if gp else s.name
            step1.append(replace(s, name=cand))
        else:
            step1.append(s)

    counts2 = Counter(s.name for s in step1)
    if all(v <= 1 for v in counts2.values()):
        return step1

    seen: dict[str, int] = {}
    out: list[SampleSpec] = []
    for s in step1:
        if counts2[s.name] > 1:
            idx = seen.get(s.name, 0) + 1
            seen[s.name] = idx
            out.append(replace(s, name=f"{s.name}#{idx}"))
        else:
            out.append(s)
    return out


class _LazyEncoder:
    """Defers loading frozen EqV3 OMat-G onto GPU until the first feature-cache miss."""

    def __init__(self, eqv3_path: Path, device: torch.device):
        self.eqv3_path = eqv3_path
        self.device = device
        self._enc: Encoder | None = None
        self.cache_hits = 0
        self.cache_misses = 0

    def encode(self, atoms, cache_dir: Path | None = None, all_depths: bool = False):
        cache_path = None
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            suffix = "_7d.pt" if all_depths else ".pt"
            cache_path = cache_dir / f"{_geometry_cache_key(atoms)}{suffix}"
            if cache_path.is_file():
                saved = torch.load(cache_path, map_location="cpu", weights_only=True)
                if all_depths:
                    if (
                        saved.get("eqv3") == OMAT_SHA256
                        and "x_even" in saved
                        and saved["x_even"].shape[0] == len(atoms)
                    ):
                        self.cache_hits += 1
                        return saved["x_even"].float(), saved["x_odd"].float()
                else:
                    if (
                        saved.get("eqv3") == OMAT_SHA256
                        and "x7" in saved
                        and saved["x7"].shape[0] == len(atoms)
                    ):
                        self.cache_hits += 1
                        return (
                            (saved["x2"], saved["x4"], saved["x7"]),
                            (
                                saved["x2_odd"].float(),
                                saved["x4_odd"].float(),
                                saved["x7_odd"].float(),
                            ),
                        )

        if self._enc is None:
            self._enc = Encoder(self.eqv3_path, self.device)
        self.cache_misses += 1
        if all_depths:
            x_even, x_odd = self._enc.extract_all_depths(atoms)
            even_cpu = x_even.detach().cpu()
            odd_cpu = x_odd.detach().cpu()
            if cache_path is not None:
                tmp = cache_path.with_suffix(".pt.tmp")
                torch.save(
                    dict(
                        eqv3=OMAT_SHA256,
                        x_even=even_cpu,
                        x_odd=odd_cpu.half(),
                    ),
                    tmp,
                )
                tmp.replace(cache_path)
            return even_cpu, odd_cpu

        (x2, x4, x7), (x2_odd, x4_odd, x7_odd) = self._enc(atoms)
        even_cpu = (x2.detach().cpu(), x4.detach().cpu(), x7.detach().cpu())
        odd_cpu = (x2_odd.detach().cpu(), x4_odd.detach().cpu(), x7_odd.detach().cpu())
        if cache_path is not None:
            tmp = cache_path.with_suffix(".pt.tmp")
            torch.save(
                dict(
                    eqv3=OMAT_SHA256,
                    x2=even_cpu[0],
                    x4=even_cpu[1],
                    x7=even_cpu[2],
                    x2_odd=odd_cpu[0].half(),
                    x4_odd=odd_cpu[1].half(),
                    x7_odd=odd_cpu[2].half(),
                ),
                tmp,
            )
            tmp.replace(cache_path)
        return even_cpu, odd_cpu

    def close(self):
        if self._enc is not None:
            del self._enc
            self._enc = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


class _CachedSample:
    def __init__(
        self,
        spec: SampleSpec,
        encoder,
        rng: np.random.Generator,
        importance_fraction: float,
        holdout_voxels_frac: float,
        val_probes: int,
        feature_cache_dir: Path | None = None,
        all_depths: bool = False,
    ):
        self.name = spec.name
        atoms_raw, total_rho = read_chgcar(spec.chgcar)
        shape = total_rho.shape
        if spec.sad_chgcar is not None:
            sad_rho = read_reference_sad(spec.sad_chgcar, atoms_raw)
            if sad_rho.shape != shape:
                raise ValueError(
                    f"SAD shape {sad_rho.shape} != CHGCAR shape {shape} for {spec.name}"
                )
        elif spec.potcar is not None:
            sad_rho = compute_sad_from_potcar(atoms_raw, shape, spec.potcar)
        else:
            raise ValueError(f"Sample {spec.name} requires either sad_chgcar or potcar")

        atoms = prepare_atoms(atoms_raw)
        vol = abs(float(np.linalg.det(atoms.cell.array)))
        nelect = float(total_rho.astype(np.float64).mean() * vol)
        if not math.isfinite(nelect) or nelect <= 1e-6:
            raise ValueError(f"Invalid electron count ({nelect}) in {spec.chgcar}")

        delta = (total_rho - sad_rho).astype(np.float32)
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite deformation density in {spec.name}")

        self.all_depths = bool(all_depths)
        if isinstance(encoder, _LazyEncoder):
            feats_even, feats_odd = encoder.encode(
                atoms, feature_cache_dir, all_depths=self.all_depths
            )
        elif self.all_depths:
            feats_even, feats_odd = encoder.extract_all_depths(atoms)
        else:
            feats_even, feats_odd = encoder(atoms)
        z, pos, edge, vec = build_graph_inputs(atoms, torch.device("cpu"))

        self.atoms = atoms
        self.cache_key = _geometry_cache_key(atoms)
        self.unique_elements = tuple(sorted(set(int(v) for v in atoms.numbers.tolist())))
        self.shape = np.asarray(shape, dtype=int)
        self.vol = vol
        self.nelect = nelect
        self.pct_scale = 100.0 * vol / nelect
        self.delta_flat = delta.ravel()
        self.n_grid = self.delta_flat.size
        self.probes = ProbeGrid(atoms, shape)

        # Store frozen EqV3 features on CPU to keep GPU memory low for large datasets.
        if self.all_depths:
            self.x_even = feats_even.detach().cpu()
            self.x_odd = feats_odd.detach().cpu()
        else:
            x2, x4, x7 = feats_even
            x2_odd, x4_odd, x7_odd = feats_odd
            self.x2 = x2.detach().cpu()
            self.x4 = x4.detach().cpu()
            self.x7 = x7.detach().cpu()
            self.x2_odd = x2_odd.detach().cpu()
            self.x4_odd = x4_odd.detach().cpu()
            self.x7_odd = x7_odd.detach().cpu()
        self.z = z
        self.pos = pos
        self.edge = edge
        self.vec = vec

        # Build train/val voxel index partitions and importance sampling CDF.
        all_idx = np.arange(self.n_grid, dtype=np.int64)
        if holdout_voxels_frac > 0.0:
            n_val = max(1, min(val_probes, int(round(self.n_grid * holdout_voxels_frac))))
            val_idx = np.sort(rng.choice(self.n_grid, size=n_val, replace=False))
            mask = np.ones(self.n_grid, dtype=bool)
            mask[val_idx] = False
            train_idx = all_idx[mask]
        else:
            n_val = min(val_probes, self.n_grid)
            val_idx = np.sort(rng.choice(self.n_grid, size=n_val, replace=False))
            train_idx = all_idx

        self.train_idx = train_idx
        self.val_idx = val_idx

        # Importance distribution over train_idx for stratified uniform + importance sampling.
        # Half (1 - alpha) of probes are drawn strictly uniformly; half (alpha) are drawn from
        # imp_probs with variance-reduced clipped self-normalized inverse-propensity weights
        # ([0.1, 5.0]), while validation (`_eval_uniform_val`) uses 100% uniform probes.
        abs_d = np.abs(self.delta_flat[train_idx]).astype(np.float64)
        eps = float(abs_d.mean()) * 0.05 + 1e-8
        imp = abs_d + eps
        imp /= imp.sum()
        self.importance_fraction = float(np.clip(importance_fraction, 0.0, 1.0))
        self.imp_probs = imp
        self.imp_cdf = np.cumsum(imp)
        self.imp_cdf[-1] = 1.0
        # Precompute clipped importance weights (1 / (M * p_i)) for fast lookup.
        self.imp_weights = np.clip(
            1.0 / (len(train_idx) * imp), 0.1, 5.0
        ).astype(np.float32)

        # Precompute fixed uniform validation probe pairs for fast epoch evaluation.
        val_ijk = np.column_stack(np.unravel_index(self.val_idx, self.shape))
        self.val_pairs = self.probes.neighbors(val_ijk)
        self.val_target = torch.from_numpy(self.delta_flat[self.val_idx].copy())

    def sample_train_probes(self, count: int, rng: np.random.Generator):
        n_imp = int(round(count * self.importance_fraction))
        n_unif = count - n_imp
        idx_parts = []
        if n_unif > 0:
            u_pos = rng.integers(0, len(self.train_idx), size=n_unif)
            idx_parts.append(self.train_idx[u_pos])
        if n_imp > 0:
            u = rng.random(n_imp)
            i_pos = np.clip(
                np.searchsorted(self.imp_cdf, u, side="right"),
                0,
                len(self.train_idx) - 1,
            )
            idx_parts.append(self.train_idx[i_pos])
            imp_w = self.imp_weights[i_pos]
            imp_w = imp_w / max(float(imp_w.mean()), 1e-8)
        else:
            imp_w = np.empty(0, dtype=np.float32)

        idx = np.concatenate(idx_parts, axis=0)
        ijk = np.column_stack(np.unravel_index(idx, self.shape))
        pairs = self.probes.neighbors(ijk)
        target = torch.from_numpy(self.delta_flat[idx].copy())
        return pairs, target, n_unif, torch.from_numpy(imp_w.copy())

    def graph_on(self, device):
        if self.all_depths:
            return (
                self.x_even.to(device),
                self.x_odd.to(device),
                self.z.to(device),
                self.pos.to(device),
                self.edge.to(device),
                self.vec.to(device),
            )
        return (
            self.x2.to(device),
            self.x4.to(device),
            self.x7.to(device),
            self.x2_odd.to(device),
            self.x4_odd.to(device),
            self.x7_odd.to(device),
            self.z.to(device),
            self.pos.to(device),
            self.edge.to(device),
            self.vec.to(device),
        )


def _forward_bridge_sample(sample: _CachedSample, bridge):
    device = next(bridge.parameters()).device
    if sample.all_depths:
        x_even, x_odd, z, pos, edge, vec = sample.graph_on(device)
        hidden = bridge(x_even, x_odd, z, edge, vec)
    else:
        x2, x4, x7, x2_odd, x4_odd, x7_odd, z, pos, edge, vec = sample.graph_on(device)
        hidden = bridge(x2, x4, x7, x2_odd, x4_odd, x7_odd, z, edge, vec)
    return hidden, z, pos, edge, vec


def _forward_sample(sample: _CachedSample, bridge, decoder, pairs, device):
    hidden, z, pos, edge, vec = _forward_bridge_sample(sample, bridge)
    coeff = decoder.coefficients(hidden, z, pos, edge, vec)
    species = decoder.probe.z_net(nn.functional.one_hot(z, num_classes=100).float())
    points, sites, vectors = (torch.as_tensor(v, device=device) for v in pairs)
    return coeff, species, points, sites, vectors


@torch.no_grad()
def _eval_uniform_val(samples, bridge, decoder, device):
    bridge.eval()
    decoder.eval()
    per_sample = {}
    errs = []
    for idx, s in enumerate(samples, 1):
        coeff, species, pts, sites, vecs = _forward_sample(
            s, bridge, decoder, s.val_pairs, device
        )
        pred = decoder.field(coeff, species, pts, sites, vecs, len(s.val_idx))
        target = s.val_target.to(device)
        err_pct = float((pred - target).abs().mean().item() * s.pct_scale)
        errs.append(err_pct)
        key = s.name if s.name not in per_sample else f"{s.name}#{idx}"
        per_sample[key] = err_pct
    mean_pct = float(np.mean(errs))
    return mean_pct, per_sample


@torch.no_grad()
def _eval_full_grid(samples, bridge, decoder, device, chunk_size=4096):
    bridge.eval()
    decoder.eval()
    per_sample = {}
    errs = []
    for idx, s in enumerate(samples, 1):
        hidden, z, pos, edge, vec = _forward_bridge_sample(s, bridge)
        coeff = decoder.coefficients(hidden, z, pos, edge, vec)
        species = decoder.probe.z_net(nn.functional.one_hot(z, num_classes=100).float())
        abs_sum = 0.0
        for start in range(0, s.n_grid, chunk_size):
            stop = min(start + chunk_size, s.n_grid)
            ijk = np.column_stack(np.unravel_index(np.arange(start, stop), s.shape))
            pts, sites, vecs = (
                torch.as_tensor(v, device=device) for v in s.probes.neighbors(ijk)
            )
            pred = decoder.field(coeff, species, pts, sites, vecs, stop - start).cpu().numpy()
            abs_sum += float(np.abs(pred - s.delta_flat[start:stop]).sum())
        err_pct = float((abs_sum / s.n_grid) * s.pct_scale)
        errs.append(err_pct)
        key = s.name if s.name not in per_sample else f"{s.name}#{idx}"
        per_sample[key] = err_pct
    mean_pct = float(np.mean(errs))
    return mean_pct, per_sample


def _split_specs(specs: list[SampleSpec], val_mode: str, val_fraction: float, rng):
    explicit_train = [s for s in specs if s.split == "train"]
    explicit_val = [s for s in specs if s.split == "val"]
    auto = [s for s in specs if s.split == "auto"]

    if explicit_val:
        train_specs = explicit_train + auto
        val_specs = explicit_val
        if not train_specs:
            raise ValueError("No training samples left after separating explicit val split")
        return train_specs, val_specs, False

    all_specs = explicit_train + auto
    if not all_specs:
        raise ValueError("No input samples supplied")

    use_struct_split = (
        val_mode == "structures"
        or (val_mode == "auto" and len(all_specs) >= 5 and val_fraction > 0.0)
    )
    if use_struct_split and len(all_specs) >= 2:
        n_val = max(1, min(len(all_specs) - 1, int(round(len(all_specs) * val_fraction))))
        perm = rng.permutation(len(all_specs))
        val_set = set(perm[:n_val].tolist())
        train_specs = [s for i, s in enumerate(all_specs) if i not in val_set]
        val_specs = [s for i, s in enumerate(all_specs) if i in val_set]
        return train_specs, val_specs, False

    return all_specs, [], True


def finetune(config: FinetuneConfig):
    """Run few-shot / domain fine-tuning and save the best checkpoint + metrics."""
    if config.scope not in ("bridge", "joint", "decoder"):
        raise ValueError(f"Unsupported scope: {config.scope!r}")

    t0 = time.time()
    device = resolve_device(config.device)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    rng = np.random.default_rng(config.seed)

    disambig_samples = _disambiguate_specs(list(config.samples))
    train_specs, val_specs, voxel_holdout = _split_specs(
        disambig_samples, config.val_mode, config.val_fraction, rng
    )
    replay_specs = (
        _disambiguate_specs([s for s in config.replay_samples if s.split != "val"])
        if config.replay_samples
        else []
    )
    print(
        f"[pxd-finetune] scope={config.scope} train_structures={len(train_specs)} "
        f"replay_pool={len(replay_specs)} val_structures={len(val_specs)} "
        f"voxel_holdout={voxel_holdout} device={device}",
        flush=True,
    )

    # 1. Load base v2.0.0 (or custom DualParity / 7-depth AttnRes) bridge + decoder upfront
    #    so architecture is known before caching frozen EqV3 features.
    bridge, decoder, base_cfg, base_state = load_bridge_decoder(
        weights=config.weights, device=device
    )
    all_depths = base_cfg.get("arch") == "AttnResXBridge"

    # 2. Cache frozen EqV3 features once per structure (reusing persistent disk cache if provided).
    t_cache = time.time()
    encoder = _LazyEncoder(config.eqv3, device)
    holdout_frac = config.val_fraction if voxel_holdout else 0.0
    fcache = Path(config.feature_cache_dir) if config.feature_cache_dir is not None else None
    train_samples = [
        _CachedSample(
            s,
            encoder,
            rng,
            config.importance_fraction,
            holdout_frac,
            config.val_probes,
            feature_cache_dir=fcache,
            all_depths=all_depths,
        )
        for s in train_specs
    ]
    val_samples = (
        train_samples
        if voxel_holdout
        else [
            _CachedSample(
                s,
                encoder,
                rng,
                0.0,
                0.0,
                config.val_probes,
                feature_cache_dir=fcache,
                all_depths=all_depths,
            )
            for s in val_specs
        ]
    )
    seen_replay_keys = {s.cache_key for s in train_samples} | {
        s.cache_key for s in val_samples
    }
    replay_samples: list[_CachedSample] = []
    skipped_replay = 0
    for s in replay_specs:
        cand_key = _geometry_cache_key(prepare_atoms(read_chgcar_header(s.chgcar)))
        if cand_key in seen_replay_keys:
            skipped_replay += 1
            continue
        seen_replay_keys.add(cand_key)
        replay_samples.append(
            _CachedSample(
                s,
                encoder,
                rng,
                config.importance_fraction,
                0.0,
                config.val_probes,
                feature_cache_dir=fcache,
                all_depths=all_depths,
            )
        )
    if skipped_replay:
        print(
            f"[pxd-finetune] deduplicated {skipped_replay} replay structure(s) "
            f"overlapping with primary train/val or duplicate replay geometries",
            flush=True,
        )
    cache_hits, cache_misses = encoder.cache_hits, encoder.cache_misses
    encoder.close()
    print(
        f"[pxd-finetune] cached EqV3 features for "
        f"{len(train_samples) + len(replay_samples) + (0 if voxel_holdout else len(val_samples))} structure(s) "
        f"in {time.time() - t_cache:.1f}s (disk hits={cache_hits}, computed={cache_misses})",
        flush=True,
    )

    # 3. Baseline evaluation before any gradient update.
    pre_val_pct, pre_val_per = _eval_uniform_val(val_samples, bridge, decoder, device)
    pre_full_pct = pre_full_per = None
    total_val_voxels = sum(s.n_grid for s in val_samples)
    do_full = config.full_grid_eval and not voxel_holdout and total_val_voxels <= 20_000_000
    if do_full:
        pre_full_pct, pre_full_per = _eval_full_grid(val_samples, bridge, decoder, device)
        print(
            f"[pxd-finetune] BEFORE: val_uniform={pre_val_pct:.4f}% | "
            f"val_full_grid={pre_full_pct:.4f}%",
            flush=True,
        )
    else:
        print(f"[pxd-finetune] BEFORE: val_uniform={pre_val_pct:.4f}%", flush=True)

    # 4. Configure trainable parameter groups and L2-SP anchor snapshot.
    train_bridge = config.scope in ("bridge", "joint")
    train_decoder = config.scope in ("decoder", "joint")
    bridge.requires_grad_(train_bridge)
    decoder.requires_grad_(train_decoder)

    param_groups = []
    if train_bridge:
        param_groups.append(dict(params=list(bridge.parameters()), lr=config.lr))
    if train_decoder:
        dec_lr = config.decoder_lr if config.scope == "joint" else config.lr
        param_groups.append(dict(params=list(decoder.parameters()), lr=dec_lr))

    trainable_params = [p for g in param_groups for p in g["params"] if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    anchor_ref_groups = (
        [[p.detach().clone() for p in g["params"]] for g in param_groups]
        if config.anchor_weight > 0.0
        else None
    )

    replay_per_pass = (
        min(len(replay_samples), max(1, int(round(len(replay_samples) * float(config.replay_ratio)))))
        if (replay_samples and config.replay_ratio > 0.0)
        else 0
    )
    active_per_pass = len(train_samples) + replay_per_pass
    steps_per_epoch = (
        config.steps_per_epoch
        if config.steps_per_epoch > 0
        else active_per_pass * max(1, config.passes_per_epoch)
    )
    grad_accum = (
        max(1, config.grad_accum)
        if config.grad_accum > 0
        else min(8, max(1, active_per_pass))
    )
    opt_steps_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    total_opt_steps = max(1, config.epochs * opt_steps_per_epoch)
    warmup_steps = (
        min(config.warmup_steps, total_opt_steps)
        if config.warmup_steps >= 0
        else min(max(1, total_opt_steps // 10), 20)
    )
    print(
        f"[pxd-finetune] trainable_params={n_trainable:,} grad_accum={grad_accum} "
        f"opt_steps/ep={opt_steps_per_epoch} warmup_steps={warmup_steps} "
        f"replay_per_pass={replay_per_pass}/{len(replay_samples)}",
        flush=True,
    )

    # Decoupled weight decay toward zero is 0 by default; pretrained anchoring is applied
    # toward theta_0 via decoupled L2-SP after each optimizer step.
    opt = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = pre_val_pct
    best_epoch = 0
    best_bridge_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}
    best_decoder_sd = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
    history = [dict(epoch=0, train_loss=None, val_uniform_pct=pre_val_pct)]

    # 5. Main fine-tuning loop with mini-batch gradient accumulation & decoupled L2-SP.
    for epoch in range(1, config.epochs + 1):
        bridge.train(train_bridge)
        decoder.train(train_decoder)
        loss_sum = 0.0
        l1_sum = 0.0

        # Build per-epoch structure schedule: 100% new train_samples + element-stratified replay.
        all_pool = train_samples + replay_samples
        n_new = len(train_samples)
        step_order = []
        while len(step_order) < steps_per_epoch:
            pass_ids = rng.permutation(n_new).tolist()
            if replay_per_pass > 0:
                r_ids = _select_stratified_replay(replay_samples, replay_per_pass, rng)
                pass_ids.extend(n_new + i for i in r_ids)
                rng.shuffle(pass_ids)
            step_order.extend(pass_ids)
        step_order = step_order[:steps_per_epoch]

        for batch_start in range(0, steps_per_epoch, grad_accum):
            batch_ids = step_order[batch_start : batch_start + grad_accum]
            bsz = len(batch_ids)
            opt.zero_grad(set_to_none=True)

            for s_idx in batch_ids:
                sample = all_pool[s_idx]
                pairs, target, n_unif, imp_w = sample.sample_train_probes(
                    config.probes_per_step, rng
                )
                target = target.to(device)

                coeff, species, pts, sites, vecs = _forward_sample(
                    sample, bridge, decoder, pairs, device
                )
                pred = decoder.field(coeff, species, pts, sites, vecs, len(target))
                diff = pred - target
                n_imp = len(target) - n_unif

                if n_unif > 0 and n_imp > 0:
                    d_u = diff[:n_unif]
                    d_i = diff[n_unif:]
                    w_i = imp_w.to(device)
                    l1_u = d_u.abs().mean() * sample.pct_scale
                    l1_i = (w_i * d_i.abs()).mean() * sample.pct_scale
                    rmse_u = (d_u.square().mean() + 1e-12).sqrt() * sample.pct_scale
                    rmse_i = ((w_i * d_i.square()).mean() + 1e-12).sqrt() * sample.pct_scale
                    l1_pct = 0.5 * (l1_u + l1_i)
                    rmse_pct = 0.5 * (rmse_u + rmse_i)
                    # Control-variate charge-neutrality penalty on unbiased uniform probes.
                    neut_pct = (pred[:n_unif].mean() - target[:n_unif].mean()).abs() * sample.pct_scale
                elif n_unif > 0:
                    l1_pct = diff.abs().mean() * sample.pct_scale
                    rmse_pct = (diff.square().mean() + 1e-12).sqrt() * sample.pct_scale
                    neut_pct = (pred.mean() - target.mean()).abs() * sample.pct_scale
                else:
                    w_i = imp_w.to(device)
                    l1_pct = (w_i * diff.abs()).mean() * sample.pct_scale
                    rmse_pct = ((w_i * diff.square()).mean() + 1e-12).sqrt() * sample.pct_scale
                    neut_pct = diff.new_tensor(0.0)

                loss = (
                    l1_pct
                    + config.rmse_weight * rmse_pct
                    + config.neutrality_weight * neut_pct
                )
                (loss / bsz).backward()
                loss_sum += float(loss.item())
                l1_sum += float(l1_pct.item())

            torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
            opt.step()
            if anchor_ref_groups is not None:
                with torch.no_grad():
                    for group, ref_group in zip(opt.param_groups, anchor_ref_groups):
                        decay = group["lr"] * config.anchor_weight
                        if decay > 0.0:
                            for p, p0 in zip(group["params"], ref_group):
                                p.add_(p0 - p, alpha=decay)
            sched.step()

        train_loss = loss_sum / steps_per_epoch
        train_l1 = l1_sum / steps_per_epoch

        if epoch % config.eval_every == 0 or epoch == config.epochs:
            val_pct, _ = _eval_uniform_val(val_samples, bridge, decoder, device)
            improved = val_pct < best_val
            if improved:
                best_val = val_pct
                best_epoch = epoch
                best_bridge_sd = {
                    k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()
                }
                best_decoder_sd = {
                    k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()
                }
            history.append(
                dict(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_l1_pct=train_l1,
                    val_uniform_pct=val_pct,
                )
            )
            if epoch == 1 or epoch == config.epochs or epoch % max(1, config.epochs // 8) == 0 or improved:
                mark = " *" if improved else ""
                print(
                    f"epoch {epoch:3d}/{config.epochs} | train_l1={train_l1:.4f}% "
                    f"| val_uniform={val_pct:.4f}% (best={best_val:.4f}%){mark}",
                    flush=True,
                )

    # 6. Restore best weights and optionally compute final exact full-grid val score.
    bridge.load_state_dict(best_bridge_sd, strict=True)
    decoder.load_state_dict(best_decoder_sd, strict=True)
    post_val_pct, post_val_per = _eval_uniform_val(val_samples, bridge, decoder, device)
    post_full_pct = post_full_per = None
    if do_full:
        post_full_pct, post_full_per = _eval_full_grid(val_samples, bridge, decoder, device)
        print(
            f"[pxd-finetune] AFTER (best ep={best_epoch}): val_uniform={post_val_pct:.4f}% | "
            f"val_full_grid={post_full_pct:.4f}% (delta={post_full_pct - pre_full_pct:+.4f} pp)",
            flush=True,
        )
    else:
        print(
            f"[pxd-finetune] AFTER (best ep={best_epoch}): val_uniform={post_val_pct:.4f}% "
            f"(delta={post_val_pct - pre_val_pct:+.4f} pp)",
            flush=True,
        )

    # 7. Save checkpoint compatible with `pxd-predict --weights`.
    out_path = Path(config.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = dict(
        bridge=best_bridge_sd,
        student=best_decoder_sd,
        config=dict(base_cfg),
        epoch=best_epoch,
        val_error_pct=post_full_pct if post_full_pct is not None else post_val_pct,
        finetune_info=dict(
            pxd_bridge_version=__version__,
            scope=config.scope,
            base_weights=str(config.weights) if config.weights else "bundled_v2.0.0",
            train_structures=[s.name for s in train_samples],
            val_structures=[s.name for s in val_samples],
            voxel_holdout=voxel_holdout,
            epochs=config.epochs,
            grad_accum=grad_accum,
            warmup_steps=warmup_steps,
            anchor_weight=config.anchor_weight,
            neutrality_weight=config.neutrality_weight,
            replay_pool_size=len(replay_samples),
            replay_per_pass=replay_per_pass,
            replay_ratio=float(config.replay_ratio),
            feature_cache_hits=cache_hits,
            feature_cache_misses=cache_misses,
            best_epoch=best_epoch,
            pre_val_uniform_pct=pre_val_pct,
            post_val_uniform_pct=post_val_pct,
            pre_val_full_grid_pct=pre_full_pct,
            post_val_full_grid_pct=post_full_pct,
        ),
    )
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(ckpt, tmp_path)
    tmp_path.replace(out_path)

    metrics = dict(
        checkpoint=str(out_path),
        elapsed_seconds=round(time.time() - t0, 2),
        trainable_parameters=n_trainable,
        scope=config.scope,
        train_structures=[s.name for s in train_samples],
        val_structures=[s.name for s in val_samples],
        voxel_holdout=voxel_holdout,
        best_epoch=best_epoch,
        before=dict(
            val_uniform_pct=pre_val_pct,
            val_uniform_per_structure=pre_val_per,
            val_full_grid_pct=pre_full_pct,
            val_full_grid_per_structure=pre_full_per,
        ),
        after=dict(
            val_uniform_pct=post_val_pct,
            val_uniform_per_structure=post_val_per,
            val_full_grid_pct=post_full_pct,
            val_full_grid_per_structure=post_full_per,
        ),
        history=history,
    )
    metrics_path = (
        Path(config.metrics_out)
        if config.metrics_out is not None
        else out_path.with_suffix(".metrics.json")
    )
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[pxd-finetune] saved weights -> {out_path} | metrics -> {metrics_path}", flush=True)
    return metrics


def _resolve_list(items, n, flag):
    if not items:
        return [None] * n
    if len(items) == 1:
        return [Path(items[0])] * n
    if len(items) == n:
        return [Path(p) for p in items]
    raise ValueError(f"{flag} must have either 1 path (shared) or {n} paths (one per CHGCAR)")


def _discover_data_dir(data_dir: Path) -> list[SampleSpec]:
    data_dir = Path(data_dir)
    candidates = [data_dir] + sorted(p for p in data_dir.iterdir() if p.is_dir())
    specs = []
    for d in candidates:
        chg = next((d / name for name in ("CHGCAR", "CHGCAR.gz") if (d / name).is_file()), None)
        if chg is None:
            continue
        sad = next(
            (d / name for name in ("SAD.CHGCAR", "SAD.CHGCAR.gz") if (d / name).is_file()),
            None,
        )
        pot = (d / "POTCAR") if (d / "POTCAR").is_file() else None
        if sad is None and pot is None:
            raise ValueError(f"Directory {d} has {chg.name} but neither SAD.CHGCAR(.gz) nor POTCAR")
        specs.append(SampleSpec(name=d.name, chgcar=chg, sad_chgcar=sad, potcar=pot))
    if not specs:
        raise ValueError(f"No VASP CHGCAR(.gz) folders found under {data_dir}")
    return specs


def _load_manifest(manifest_path: Path) -> list[SampleSpec]:
    manifest_path = Path(manifest_path)
    base = manifest_path.parent
    raw = json.loads(manifest_path.read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Manifest {manifest_path} must be a non-empty JSON list")

    def res(p):
        if p is None:
            return None
        pp = Path(p)
        return pp if pp.is_absolute() else (base / pp)

    specs = []
    generic_dirs = {"ref", "pert", "scf", "static", "relax", "inputs", "run"}
    for i, item in enumerate(raw):
        chg = res(item["chgcar"])
        raw_name = item.get("name")
        if raw_name:
            name = str(raw_name)
        else:
            parent_name = chg.parent.name
            gp_name = chg.parent.parent.name
            if parent_name.lower() in generic_dirs and gp_name:
                name = f"{gp_name}/{parent_name}"
            else:
                name = parent_name or f"sample_{i}"
        specs.append(
            SampleSpec(
                name=name,
                chgcar=chg,
                sad_chgcar=res(item.get("sad_chgcar")),
                potcar=res(item.get("potcar")),
                split=str(item.get("split", "auto")),
            )
        )
    return _disambiguate_specs(specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"PxD-Bridge {__version__}")
    parser.add_argument("--eqv3", required=True, type=Path, help="Upstream omat24_gradient.pt")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional starting PxD-Bridge checkpoint (.pt); defaults to bundled v2.0.0",
    )
    parser.add_argument(
        "--output", "-o", required=True, type=Path, help="Output fine-tuned checkpoint (.pt)"
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--chgcar", nargs="+", type=Path, help="One or more training VASP CHGCAR(.gz) files"
    )
    src.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing VASP subfolders with CHGCAR(.gz) + POTCAR or SAD.CHGCAR(.gz)",
    )
    src.add_argument(
        "--manifest",
        type=Path,
        help="JSON list of {chgcar, potcar|sad_chgcar, split?, name?}",
    )

    parser.add_argument(
        "--sad-chgcar", nargs="+", type=Path, help="SAD.CHGCAR(.gz) matching --chgcar (1 or N)"
    )
    parser.add_argument(
        "--potcar", nargs="+", type=Path, help="VASP PAW POTCAR matching --chgcar (1 or N)"
    )
    parser.add_argument(
        "--val-chgcar", nargs="+", type=Path, help="Optional explicit validation CHGCAR(.gz) files"
    )
    parser.add_argument(
        "--val-sad-chgcar", nargs="+", type=Path, help="Optional validation SAD.CHGCAR(.gz)"
    )
    parser.add_argument(
        "--val-potcar", nargs="+", type=Path, help="Optional validation POTCAR (defaults to --potcar)"
    )

    parser.add_argument(
        "--scope",
        choices=["bridge", "joint", "decoder"],
        default="bridge",
        help="Trainable scope: bridge (default, 765k params), joint (2.83M), or decoder (2.07M)",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--passes-per-epoch", type=int, default=4)
    parser.add_argument("--probes", type=int, default=1024, help="Voxels sampled per step")
    parser.add_argument("--val-probes", type=int, default=8192)
    parser.add_argument("--importance-fraction", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-mode", choices=["auto", "structures", "voxels"], default="auto")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=1.5e-5)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Standard weight decay toward zero (default 0.0; use --anchor-weight for L2-SP)",
    )
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=1e-2,
        help="Decoupled L2-SP anchor decay toward base pretrained weights (0 disables)",
    )
    parser.add_argument("--rmse-weight", type=float, default=0.25)
    parser.add_argument(
        "--neutrality-weight",
        type=float,
        default=0.1,
        help="Control-variate zero-integral neutrality penalty on uniform probes (0 disables)",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=0,
        help="Structures accumulated per optimizer step (0 -> auto min(8, n_train))",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=-1,
        help="Linear LR warmup optimizer steps (<0 -> auto min(max(1, total_steps//10), 20))",
    )
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=None,
        help="Optional persistent disk cache for frozen EqV3 features (skips recomputing old structures)",
    )
    replay_src = parser.add_mutually_exclusive_group()
    replay_src.add_argument(
        "--replay-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest of previous training structures for continual experience replay",
    )
    replay_src.add_argument(
        "--replay-data-dir",
        type=Path,
        default=None,
        help="Optional directory of previous VASP subfolders for continual experience replay",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.3,
        help="Fraction of replay pool mixed per pass via element-stratified sampling (default 0.3)",
    )
    parser.add_argument("--seed", type=int, default=42)
    default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument(
        "--device",
        default=default_dev,
        help=f"Execution device: 'cpu', 'cuda', or 'cuda:<index>' (default: {default_dev})",
    )
    parser.add_argument("--no-full-eval", action="store_true")
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()

    try:
        dev_str = str(resolve_device(args.device))
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.manifest is not None:
        specs = _load_manifest(args.manifest)
    elif args.data_dir is not None:
        specs = _discover_data_dir(args.data_dir)
    else:
        n = len(args.chgcar)
        sads = _resolve_list(args.sad_chgcar, n, "--sad-chgcar")
        pots = _resolve_list(args.potcar, n, "--potcar")
        for p, s, pot in zip(args.chgcar, sads, pots):
            if s is None and pot is None:
                parser.error("With --chgcar, supply either --sad-chgcar or --potcar for every file")
        specs = [
            SampleSpec(
                name=(
                    f"{p.parent.name}/{p.name}"
                    if (n > 1 and p.parent.name)
                    else (p.parent.name or p.name)
                ),
                chgcar=p,
                sad_chgcar=s,
                potcar=pot,
                split="train" if args.val_chgcar else "auto",
            )
            for p, s, pot in zip(args.chgcar, sads, pots)
        ]

    if args.val_chgcar:
        nv = len(args.val_chgcar)
        vsads = _resolve_list(args.val_sad_chgcar, nv, "--val-sad-chgcar")
        vpot_src = args.val_potcar if args.val_potcar else (
            args.potcar if (args.potcar and len(args.potcar) == 1) else None
        )
        vpots = _resolve_list(vpot_src, nv, "--val-potcar")
        for p, s, pot in zip(args.val_chgcar, vsads, vpots):
            if s is None and pot is None:
                auto_sad = next(
                    (p.parent / nm for nm in ("SAD.CHGCAR", "SAD.CHGCAR.gz") if (p.parent / nm).is_file()),
                    None,
                )
                auto_pot = (p.parent / "POTCAR") if (p.parent / "POTCAR").is_file() else None
                s, pot = auto_sad, auto_pot
            if s is None and pot is None:
                parser.error(
                    f"Validation CHGCAR {p} requires --val-potcar, --val-sad-chgcar, "
                    f"a single shared --potcar, or a sibling POTCAR / SAD.CHGCAR(.gz)"
                )
            vname = f"val/{p.parent.name}/{p.name}" if p.parent.name else f"val/{p.name}"
            specs.append(
                SampleSpec(
                    name=vname,
                    chgcar=p,
                    sad_chgcar=s,
                    potcar=pot,
                    split="val",
                )
            )

    replay_specs = None
    if args.replay_manifest is not None:
        replay_specs = _load_manifest(args.replay_manifest)
    elif args.replay_data_dir is not None:
        replay_specs = _discover_data_dir(args.replay_data_dir)

    cfg = FinetuneConfig(
        eqv3=args.eqv3,
        output=args.output,
        samples=specs,
        weights=args.weights,
        scope=args.scope,
        epochs=args.epochs,
        passes_per_epoch=args.passes_per_epoch,
        probes_per_step=args.probes,
        val_probes=args.val_probes,
        importance_fraction=args.importance_fraction,
        val_fraction=args.val_fraction,
        val_mode=args.val_mode,
        lr=args.lr,
        decoder_lr=args.decoder_lr,
        weight_decay=args.weight_decay,
        anchor_weight=args.anchor_weight,
        rmse_weight=args.rmse_weight,
        neutrality_weight=args.neutrality_weight,
        grad_accum=args.grad_accum,
        warmup_steps=args.warmup_steps,
        feature_cache_dir=args.feature_cache_dir,
        replay_samples=replay_specs,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
        device=dev_str,
        full_grid_eval=not args.no_full_eval,
        metrics_out=args.metrics_out,
    )
    finetune(cfg)


if __name__ == "__main__":
    main()
