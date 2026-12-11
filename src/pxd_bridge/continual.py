"""[Beta] Continual universal pretraining for PxD-Bridge via a memory-mapped Sample Bank + WSD + EMA.

Experimental / Beta workflow for scaling universal DFT density models (e.g. 1.6k -> 5k -> 50k
structures) without full-dataset retraining, recency bias, or RAM bottlenecks:

  1. `pxd-continual ingest`: Convert new VASP CHGCAR(.gz) runs (or pre-cached geometry/total/sad
     folders) once into an indexed, memory-mapped Sample Bank (`bank/`). Frozen EqV3 OMat-G
     dual-parity features, deformation density `delta.npy`, and stratified importance pools are
     persisted on disk; existing geometries are automatically deduplicated.
  2. `pxd-continual train`: Warmup-Stable-Decay (WSD) continual trainer with bounded-LRU `mmap`
     streaming (0s startup, <4 GB RAM even at 50,000+ structures), AdamW momentum persistence,
     and exponential moving average (EMA) weights:
       - Stable / Assimilate phase: oversamples newly ingested batch(es) alongside rare-element-
         stratified replay from the historical bank, then snapshots `trunk.pt` (preserving live
         weights, EMA, and AdamW moments at stable LR for future continual rounds).
       - Cooldown / Release phase: forks in-memory from `trunk.pt`, switches to uniform full-bank
         sampling across all training structures, cosine-decays LR to near zero, and exports
         EMA weights to a `pxd-predict`-compatible release checkpoint.
  3. `pxd-continual status`: Inspect bank size, batch breakdown, and periodic-table coverage.
"""

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import time
from pathlib import Path

from ase import Atoms
import numpy as np
import torch
from torch import nn

from . import __version__
from .density import (
    ProbeGrid,
    build_bridge_decoder_from_config,
    build_graph_inputs,
    load_bridge_decoder,
    prepare_atoms,
)
from .encoder import OMAT_SHA256, Encoder, resolve_device
from .finetune import (
    SampleSpec,
    _disambiguate_specs,
    _discover_data_dir,
    _geometry_cache_key,
    _load_manifest,
    _resolve_list,
)
from .sad import compute_sad_from_potcar, read_chgcar, read_chgcar_header, read_reference_sad

IMP_POOL_SIZE = 65536
DEFAULT_BRIDGE_LR = 5e-5
DEFAULT_DECODER_LR = 8e-6


def _atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _load_bank_index(bank_dir: Path) -> list[dict]:
    idx_path = Path(bank_dir) / "index.json"
    if not idx_path.is_file():
        return []
    return json.loads(idx_path.read_text())


def _discover_precached_dirs(dirs: list[Path]) -> list[tuple[str, Path]]:
    """Discover pre-cached folders containing geometry.npz + total.npy + sad.npy."""
    found = []
    for root in dirs:
        root = Path(root)
        cands = [root] + sorted(p for p in root.iterdir() if p.is_dir())
        for d in cands:
            if (d / "geometry.npz").is_file() and (d / "total.npy").is_file() and (d / "sad.npy").is_file():
                found.append((d.name, d))
    return found


def ingest_to_bank(
    bank_dir: Path,
    eqv3_path: Path,
    specs: list[SampleSpec] | None = None,
    precached: list[tuple[str, Path]] | None = None,
    batch_tag: str = "batch",
    val_probes: int = 2048,
    val_fraction: float = 0.02,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Ingest new VASP structures into `bank_dir`, deduplicating by exact geometry hash."""
    bank_dir = Path(bank_dir)
    samples_root = bank_dir / "samples"
    samples_root.mkdir(parents=True, exist_ok=True)

    index = _load_bank_index(bank_dir)
    known = {entry["key"]: entry for entry in index}

    items: list[tuple[str, object]] = []
    for s in specs or []:
        items.append(("spec", s))
    for p in precached or []:
        items.append(("precached", p))
    if not items:
        raise ValueError("Supply at least one input structure to ingest")

    if not (0.0 <= float(val_fraction) < 1.0):
        raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")
    if val_probes <= 0:
        raise ValueError(f"val_probes must be positive, got {val_probes}")

    dev = resolve_device(device)
    encoder: Encoder | None = None
    rng = np.random.default_rng(seed)
    added = 0
    skipped = 0
    t0 = time.time()

    for idx, (kind, payload) in enumerate(items, 1):
        if kind == "spec":
            spec: SampleSpec = payload
            name = spec.name
            split = str(spec.split)
            if split not in ("train", "val", "auto"):
                raise ValueError(f"Unsupported split {split!r} in {name}")
            if spec.sad_chgcar is None and spec.potcar is None:
                raise ValueError(f"Sample {name} requires either sad_chgcar or potcar")
            # Fast header-only geometry check before decompressing volumetric CHGCAR or computing FFT SAD
            atoms_hdr = prepare_atoms(read_chgcar_header(spec.chgcar))
            key_hdr = _geometry_cache_key(atoms_hdr)
            sdir_hdr = samples_root / key_hdr
            if key_hdr in known and (sdir_hdr / "features.pt").is_file() and (sdir_hdr / "delta.npy").is_file():
                if split in ("train", "val"):
                    known[key_hdr]["split"] = split
                elif "split" not in known[key_hdr]:
                    known[key_hdr]["split"] = "auto"
                skipped += 1
                continue

            atoms_raw, total_rho = read_chgcar(spec.chgcar)
            shape = total_rho.shape
            if spec.sad_chgcar is not None:
                sad_rho = read_reference_sad(spec.sad_chgcar, atoms_raw)
                if sad_rho.shape != shape:
                    raise ValueError(
                        f"SAD shape {sad_rho.shape} != CHGCAR shape {shape} for {name}"
                    )
            else:
                sad_rho = compute_sad_from_potcar(atoms_raw, shape, spec.potcar)
        else:
            name, d = payload
            split = "auto"
            with np.load(d / "geometry.npz", allow_pickle=False) as g:
                atoms_raw = Atoms(numbers=g["numbers"], positions=g["positions"], cell=g["cell"], pbc=True)
            atoms_hdr = prepare_atoms(atoms_raw)
            key_hdr = _geometry_cache_key(atoms_hdr)
            sdir_hdr = samples_root / key_hdr
            if key_hdr in known and (sdir_hdr / "features.pt").is_file() and (sdir_hdr / "delta.npy").is_file():
                if "split" not in known[key_hdr]:
                    known[key_hdr]["split"] = "auto"
                skipped += 1
                continue
            total_rho = np.load(d / "total.npy", mmap_mode="r", allow_pickle=False)
            sad_rho = np.load(d / "sad.npy", mmap_mode="r", allow_pickle=False)
            shape = total_rho.shape

        atoms = prepare_atoms(atoms_raw)
        key = _geometry_cache_key(atoms)
        sdir = samples_root / key
        if key in known and (sdir / "features.pt").is_file() and (sdir / "delta.npy").is_file():
            if split in ("train", "val"):
                known[key]["split"] = split
            elif "split" not in known[key]:
                known[key]["split"] = "auto"
            skipped += 1
            continue

        vol = abs(float(np.linalg.det(atoms.cell.array)))
        nelect = float(np.asarray(total_rho, dtype=np.float64).mean() * vol)
        if not math.isfinite(nelect) or nelect <= 1e-6:
            raise ValueError(f"Invalid electron count ({nelect}) in {name}")

        delta = (np.asarray(total_rho, dtype=np.float32) - np.asarray(sad_rho, dtype=np.float32)).ravel()
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite deformation density in {name}")

        if encoder is None:
            encoder = Encoder(eqv3_path, dev)
        (x2, x4, x7), (x2_odd, x4_odd, x7_odd) = encoder(atoms)
        z, pos, edge, vec = build_graph_inputs(atoms, torch.device("cpu"))

        n_grid = int(delta.size)
        shape_arr = np.asarray(shape, dtype=int)
        probes = ProbeGrid(atoms, shape_arr)

        # Partition fixed validation voxels from training voxels
        if split == "val":
            n_val = min(val_probes, n_grid)
        else:
            n_val = max(1, min(val_probes, int(round(n_grid * val_fraction))))
            if n_grid > 1:
                n_val = min(n_val, n_grid - 1)
        val_idx = np.sort(rng.choice(n_grid, size=n_val, replace=False)).astype(np.int64)
        mask = np.ones(n_grid, dtype=bool)
        mask[val_idx] = False
        train_idx = np.nonzero(mask)[0].astype(np.int64)
        if len(train_idx) == 0:
            train_idx = np.arange(n_grid, dtype=np.int64)

        val_ijk = np.column_stack(np.unravel_index(val_idx, shape_arr))
        val_pairs = tuple(torch.from_numpy(v) for v in probes.neighbors(val_ijk))
        val_target = torch.from_numpy(delta[val_idx].copy())

        # Pre-draw compact clipped Horvitz-Thompson importance pool (384 KB vs 8 MB float64 CDF)
        abs_d = np.abs(delta[train_idx]).astype(np.float64)
        mean_abs = float(abs_d.mean())
        imp = abs_d + (mean_abs * 0.05 + 1e-8)
        imp /= imp.sum()
        imp_w_all = np.clip(1.0 / (len(train_idx) * imp), 0.1, 5.0).astype(np.float32)
        pool_n = min(IMP_POOL_SIZE, max(4096, len(train_idx)))
        draw_pos = rng.choice(len(train_idx), size=pool_n, replace=True, p=imp)
        imp_pool_idx = train_idx[draw_pos].astype(np.int32)
        imp_pool_w = imp_w_all[draw_pos].astype(np.float16)

        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "delta.tmp.npy", delta)
        (sdir / "delta.tmp.npy").replace(sdir / "delta.npy")

        np.savez(
            sdir / "imp_pool.tmp.npz",
            imp_idx=imp_pool_idx,
            imp_w=imp_pool_w,
            val_idx=val_idx.astype(np.int32),
        )
        (sdir / "imp_pool.tmp.npz").replace(sdir / "imp_pool.npz")

        feat_tmp = sdir / "features.pt.tmp"
        torch.save(
            dict(
                key=key,
                name=name,
                eqv3=OMAT_SHA256,
                numbers=atoms.numbers.astype(np.int64),
                positions=atoms.positions.astype(np.float64),
                cell=atoms.cell.array.astype(np.float64),
                shape=shape_arr.tolist(),
                vol=vol,
                nelect=nelect,
                pct_scale=100.0 * vol / nelect,
                x2=x2.detach().cpu(),
                x4=x4.detach().cpu(),
                x7=x7.detach().cpu(),
                x2_odd=x2_odd.detach().cpu().half(),
                x4_odd=x4_odd.detach().cpu().half(),
                x7_odd=x7_odd.detach().cpu().half(),
                z=z,
                pos=pos,
                edge=edge,
                vec=vec,
                val_pairs=val_pairs,
                val_target=val_target,
                n_val=int(n_val),
            ),
            feat_tmp,
        )
        feat_tmp.replace(sdir / "features.pt")

        entry = dict(
            key=key,
            name=name,
            batch=batch_tag,
            split=split,
            elements=sorted(set(int(v) for v in atoms.numbers.tolist())),
            natoms=int(len(atoms)),
            shape=shape_arr.tolist(),
            n_grid=n_grid,
            vol=vol,
            nelect=nelect,
            pct_scale=100.0 * vol / nelect,
            mean_abs_delta=mean_abs,
        )
        known[key] = entry
        added += 1
        if added % 50 == 0 or idx == len(items):
            _atomic_write_json(bank_dir / "index.json", list(known.values()))
            print(
                f"[pxd-continual beta | ingest] processed {idx}/{len(items)} "
                f"(added={added}, skipped={skipped}) in {time.time() - t0:.1f}s",
                flush=True,
            )

    if encoder is not None:
        del encoder
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    final_index = list(known.values())
    _atomic_write_json(bank_dir / "index.json", final_index)
    n_val_entries = sum(1 for e in final_index if e.get("split", "auto") == "val")
    summary = dict(
        bank_dir=str(bank_dir),
        added=added,
        skipped=skipped,
        total_in_bank=len(final_index),
        train_in_bank=len(final_index) - n_val_entries,
        val_in_bank=n_val_entries,
        distinct_elements=len({z for e in final_index for z in e["elements"]}),
        elapsed_seconds=round(time.time() - t0, 2),
    )
    print(f"[pxd-continual beta | ingest] DONE: {json.dumps(summary)}", flush=True)
    return summary


class _BankSampleHandle:
    """Lightweight on-demand sample handle backed by mmap delta.npy + ProbeGrid."""

    def __init__(self, sample_dir: Path):
        feat = torch.load(sample_dir / "features.pt", map_location="cpu", weights_only=False)
        if feat.get("eqv3") != OMAT_SHA256:
            raise ValueError(f"EqV3 signature mismatch in {sample_dir}")
        self.key = feat["key"]
        self.name = feat["name"]
        self.shape = np.asarray(feat["shape"], dtype=int)
        self.pct_scale = float(feat["pct_scale"])
        self.x2 = feat["x2"]
        self.x4 = feat["x4"]
        self.x7 = feat["x7"]
        self.x2_odd = feat["x2_odd"].float()
        self.x4_odd = feat["x4_odd"].float()
        self.x7_odd = feat["x7_odd"].float()
        self.z = feat["z"]
        self.pos = feat["pos"]
        self.edge = feat["edge"]
        self.vec = feat["vec"]
        self.val_pairs = feat["val_pairs"]
        self.val_target = feat["val_target"]
        self.n_val = int(feat["n_val"])

        atoms = Atoms(numbers=feat["numbers"], positions=feat["positions"], cell=feat["cell"], pbc=True)
        self.probes = ProbeGrid(atoms, self.shape)
        self.delta_mmap = np.load(sample_dir / "delta.npy", mmap_mode="r", allow_pickle=False)
        self.n_grid = int(self.delta_mmap.size)
        with np.load(sample_dir / "imp_pool.npz", allow_pickle=False) as pool:
            self.imp_idx = pool["imp_idx"]
            self.imp_w = pool["imp_w"].astype(np.float32)
            self.val_set = set(pool["val_idx"].tolist())

    def sample_train_probes(self, count: int, importance_fraction: float, rng: np.random.Generator):
        imp_frac = float(np.clip(importance_fraction, 0.0, 1.0))
        n_imp = int(round(count * imp_frac))
        n_unif = count - n_imp
        parts = []
        if n_unif > 0:
            if len(self.val_set) >= self.n_grid:
                parts.append(rng.integers(0, self.n_grid, size=n_unif, dtype=np.int64))
            else:
                # Fast rejection against tiny ~2% val_set to keep train/val voxels strictly disjoint
                u_cand = rng.integers(0, self.n_grid, size=int(n_unif * 1.15) + 16)
                u_keep = [int(i) for i in u_cand if int(i) not in self.val_set][:n_unif]
                while len(u_keep) < n_unif:
                    c = int(rng.integers(0, self.n_grid))
                    if c not in self.val_set:
                        u_keep.append(c)
                parts.append(np.asarray(u_keep, dtype=np.int64))
        if n_imp > 0:
            p_pos = rng.integers(0, len(self.imp_idx), size=n_imp)
            parts.append(self.imp_idx[p_pos].astype(np.int64))
            imp_w = self.imp_w[p_pos]
            imp_w = imp_w / max(float(imp_w.mean()), 1e-8)
        else:
            imp_w = np.empty(0, dtype=np.float32)

        idx = np.concatenate(parts, axis=0)
        ijk = np.column_stack(np.unravel_index(idx, self.shape))
        pairs = self.probes.neighbors(ijk)
        target = torch.from_numpy(np.asarray(self.delta_mmap[idx], dtype=np.float32).copy())
        return pairs, target, n_unif, torch.from_numpy(imp_w.copy())

    def graph_on(self, device):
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


class SampleBank:
    """Bounded-LRU streaming reader over `bank/` keeping RAM constant at any dataset scale."""

    def __init__(self, bank_dir: Path, lru_size: int = 256):
        self.bank_dir = Path(bank_dir)
        self.entries = _load_bank_index(self.bank_dir)
        if not self.entries:
            raise ValueError(f"Sample bank {self.bank_dir} is empty; run `pxd-continual ingest` first")
        self.train_entries = [e for e in self.entries if e.get("split", "auto") != "val"]
        self.val_entries = [e for e in self.entries if e.get("split", "auto") == "val"]
        if not self.train_entries:
            raise ValueError(
                f"Sample bank {self.bank_dir} has no training structures "
                f"(all {len(self.entries)} entries have split='val')"
            )
        self.by_key = {e["key"]: e for e in self.entries}
        self.lru_size = max(16, int(lru_size))
        self._cache: OrderedDict[str, _BankSampleHandle] = OrderedDict()

    def get(self, key: str) -> _BankSampleHandle:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        handle = _BankSampleHandle(self.bank_dir / "samples" / key)
        self._cache[key] = handle
        while len(self._cache) > self.lru_size:
            self._cache.popitem(last=False)
        return handle

    def select_eval_keys(self, max_structures: int, rng: np.random.Generator) -> list[str]:
        """Select a deterministic, rare-element-covering subset of keys for fast validation."""
        pool = self.val_entries if self.val_entries else self.train_entries
        n = len(pool)
        if max_structures <= 0 or n <= max_structures:
            return [e["key"] for e in pool]
        by_elem: dict[int, list[int]] = {}
        for i, e in enumerate(pool):
            for z_val in e["elements"]:
                by_elem.setdefault(z_val, []).append(i)
        chosen: set[int] = set()
        for z_val in sorted(by_elem, key=lambda k: len(by_elem[k])):
            if len(chosen) >= max_structures:
                break
            cands = by_elem[z_val]
            if not any(i in chosen for i in cands):
                chosen.add(int(cands[int(rng.integers(0, len(cands)))]))
        if len(chosen) < max_structures:
            rem = [i for i in range(n) if i not in chosen]
            chosen.update(int(i) for i in rng.choice(rem, size=max_structures - len(chosen), replace=False))
        return [pool[i]["key"] for i in sorted(chosen)]

    def draw_batch_keys(
        self,
        batch_size: int,
        rng: np.random.Generator,
        focus_batches: set[str] | None = None,
        new_weight: float = 1.0,
        element_balance_power: float = 0.25,
    ) -> list[str]:
        """Draw training structure keys with optional new-batch oversampling (Stable) or uniform weights (Cooldown)."""
        elem_counts: dict[int, int] = {}
        for e in self.train_entries:
            for z_val in e["elements"]:
                elem_counts[z_val] = elem_counts.get(z_val, 0) + 1

        weights = np.ones(len(self.train_entries), dtype=np.float64)
        for i, e in enumerate(self.train_entries):
            if element_balance_power > 0.0 and e["elements"]:
                rarest = min(elem_counts[z_val] for z_val in e["elements"])
                weights[i] *= (1.0 / max(1, rarest)) ** element_balance_power
            if focus_batches and e["batch"] in focus_batches and new_weight > 1.0:
                weights[i] *= float(new_weight)
        weights /= weights.sum()
        replace = len(self.train_entries) < batch_size
        picked = rng.choice(len(self.train_entries), size=batch_size, replace=replace, p=weights)
        return [self.train_entries[int(i)]["key"] for i in picked]


def _clone_sd(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _update_ema(ema_sd: dict[str, torch.Tensor], module: nn.Module, decay: float):
    with torch.no_grad():
        for k, v in module.state_dict().items():
            if v.is_floating_point():
                ema_sd[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_sd[k].copy_(v)


@torch.no_grad()
def _eval_bank_keys(bank: SampleBank, keys: list[str], bridge: nn.Module, decoder: nn.Module, device) -> float:
    bridge.eval()
    decoder.eval()
    errs = []
    for key in keys:
        s = bank.get(key)
        x2, x4, x7, x2o, x4o, x7o, z, pos, edge, vec = s.graph_on(device)
        hidden = bridge(x2, x4, x7, x2o, x4o, x7o, z, edge, vec)
        coeff = decoder.coefficients(hidden, z, pos, edge, vec)
        species = decoder.probe.z_net(nn.functional.one_hot(z, num_classes=100).float())
        pts, sites, vecs = (t.to(device) for t in s.val_pairs)
        pred = decoder.field(coeff, species, pts, sites, vecs, s.n_val)
        errs.append(float((pred - s.val_target.to(device)).abs().mean().item() * s.pct_scale))
    return float(np.mean(errs))


def _step_batch(
    bank: SampleBank,
    keys: list[str],
    bridge: nn.Module,
    decoder: nn.Module,
    opt: torch.optim.Optimizer,
    trainable_params: list[nn.Parameter],
    probes_per_step: int,
    importance_fraction: float,
    rmse_weight: float,
    neutrality_weight: float,
    grad_clip: float,
    rng: np.random.Generator,
    device: torch.device,
) -> float:
    opt.zero_grad(set_to_none=True)
    bsz = len(keys)
    l1_sum = 0.0
    for key in keys:
        s = bank.get(key)
        pairs, target, n_unif, imp_w = s.sample_train_probes(probes_per_step, importance_fraction, rng)
        target = target.to(device)
        x2, x4, x7, x2o, x4o, x7o, z, pos, edge, vec = s.graph_on(device)
        hidden = bridge(x2, x4, x7, x2o, x4o, x7o, z, edge, vec)
        coeff = decoder.coefficients(hidden, z, pos, edge, vec)
        species = decoder.probe.z_net(nn.functional.one_hot(z, num_classes=100).float())
        pts, sites, vecs = (torch.as_tensor(v, device=device) for v in pairs)
        pred = decoder.field(coeff, species, pts, sites, vecs, len(target))
        diff = pred - target
        n_imp = len(target) - n_unif

        if n_unif > 0 and n_imp > 0:
            d_u, d_i = diff[:n_unif], diff[n_unif:]
            w_i = imp_w.to(device)
            l1_pct = 0.5 * (d_u.abs().mean() + (w_i * d_i.abs()).mean()) * s.pct_scale
            rmse_pct = 0.5 * (
                (d_u.square().mean() + 1e-12).sqrt() + ((w_i * d_i.square()).mean() + 1e-12).sqrt()
            ) * s.pct_scale
            neut_pct = (pred[:n_unif].mean() - target[:n_unif].mean()).abs() * s.pct_scale
        elif n_unif > 0:
            l1_pct = diff.abs().mean() * s.pct_scale
            rmse_pct = (diff.square().mean() + 1e-12).sqrt() * s.pct_scale
            neut_pct = (pred.mean() - target.mean()).abs() * s.pct_scale
        else:
            w_i = imp_w.to(device)
            l1_pct = (w_i * diff.abs()).mean() * s.pct_scale
            rmse_pct = ((w_i * diff.square()).mean() + 1e-12).sqrt() * s.pct_scale
            neut_pct = diff.new_tensor(0.0)

        loss = l1_pct + rmse_weight * rmse_pct + neutrality_weight * neut_pct
        (loss / bsz).backward()
        l1_sum += float(l1_pct.item())

    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
    opt.step()
    return l1_sum / bsz


def train_continual_wsd(
    bank_dir: Path,
    trunk_out: Path,
    release_out: Path | None = None,
    resume_trunk: Path | None = None,
    base_weights: Path | None = None,
    scope: str = "joint",
    stable_steps: int = 600,
    cooldown_steps: int = 200,
    warmup_steps: int = 40,
    grad_accum: int = 8,
    probes_per_step: int = 1024,
    importance_fraction: float = 0.5,
    lr: float | None = None,
    decoder_lr: float | None = None,
    ema_decay: float = 0.995,
    focus_batches: list[str] | None = None,
    new_weight: float = 3.0,
    eval_every: int = 100,
    eval_structures: int = 256,
    lru_size: int = 256,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Run Warmup-Stable-Decay continual universal training over `bank_dir`."""
    if scope not in ("bridge", "joint", "decoder"):
        raise ValueError(f"Unsupported scope: {scope!r}")

    if not (0.0 <= float(importance_fraction) <= 1.0):
        raise ValueError(f"importance_fraction must be in [0.0, 1.0], got {importance_fraction}")

    t0 = time.time()
    dev = resolve_device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    bank = SampleBank(bank_dir, lru_size=lru_size)
    all_batches = sorted({e["batch"] for e in bank.train_entries})

    # Load from existing WSD trunk (preserving live weights + EMA + AdamW moments) or initialize fresh trunk
    trunk_state = None
    if resume_trunk is not None:
        resume_path = Path(resume_trunk)
        if resume_path.is_file():
            try:
                trunk_state = torch.load(resume_path, map_location="cpu", weights_only=True)
            except Exception:
                trunk_state = torch.load(resume_path, map_location="cpu", weights_only=False)
            for req_key in ("bridge", "student", "ema_bridge", "ema_student", "config"):
                if req_key not in trunk_state:
                    raise ValueError(f"Trunk checkpoint {resume_path} is missing required key {req_key!r}")
            base_cfg = dict(trunk_state["config"])
            if base_cfg.get("arch") == "AttnResXBridge":
                raise ValueError(
                    "pxd-continual SampleBank caches 3-depth DualParityBridge features; "
                    "use pxd-finetune for 7-depth AttnResBridge checkpoints"
                )
            bridge, decoder = build_bridge_decoder_from_config(base_cfg)
            bridge.load_state_dict(trunk_state["bridge"], strict=True)
            decoder.load_state_dict(trunk_state["student"], strict=True)
            bridge.to(dev)
            decoder.to(dev)
            ema_bridge = {k: v.to(dev) for k, v in trunk_state["ema_bridge"].items()}
            ema_student = {k: v.to(dev) for k, v in trunk_state["ema_student"].items()}
            prev_steps = int(trunk_state.get("total_stable_steps", 0))
            prev_batches = set(trunk_state.get("seen_batches", []))
        elif resume_path.resolve() != Path(trunk_out).resolve():
            raise FileNotFoundError(f"--resume-trunk checkpoint not found: {resume_path}")
        else:
            print(
                f"[pxd-continual beta] trunk {resume_path} does not exist yet; "
                f"initializing fresh WSD trunk from {base_weights or 'bundled v2.0.0'}",
                flush=True,
            )

    if trunk_state is None:
        bridge, decoder, base_cfg, _ = load_bridge_decoder(weights=base_weights, device=dev)
        if base_cfg.get("arch") == "AttnResXBridge":
            raise ValueError(
                "pxd-continual SampleBank caches 3-depth DualParityBridge features; "
                "use pxd-finetune for 7-depth AttnResBridge checkpoints"
            )
        ema_bridge = _clone_sd(bridge)
        ema_student = _clone_sd(decoder)
        prev_steps = 0
        prev_batches = set()

    # Auto-detect newly ingested batches if --focus-batch was not explicitly specified
    if focus_batches:
        focus_set = set(focus_batches)
        unknown_batches = sorted(focus_set - set(all_batches))
        if unknown_batches:
            print(
                f"[pxd-continual beta] WARNING: --focus-batch tag(s) {unknown_batches} "
                f"not present in bank training batches {all_batches}",
                flush=True,
            )
    else:
        unseen_batches = set(all_batches) - prev_batches
        focus_set = unseen_batches if (unseen_batches and prev_batches) else set()

    train_bridge = scope in ("bridge", "joint")
    train_decoder = scope in ("decoder", "joint")
    bridge.requires_grad_(train_bridge)
    decoder.requires_grad_(train_decoder)

    init_lr = float(DEFAULT_BRIDGE_LR if lr is None else lr)
    init_dlr = (
        float(DEFAULT_DECODER_LR if decoder_lr is None else decoder_lr)
        if scope == "joint"
        else init_lr
    )
    override_lrs: list[float | None] = []
    param_groups = []
    if train_bridge:
        param_groups.append(dict(params=list(bridge.parameters()), lr=init_lr, base_lr=init_lr))
        override_lrs.append(float(lr) if lr is not None else None)
    if train_decoder:
        param_groups.append(dict(params=list(decoder.parameters()), lr=init_dlr, base_lr=init_dlr))
        dec_override = decoder_lr if scope == "joint" else lr
        override_lrs.append(float(dec_override) if dec_override is not None else None)
    trainable_params = [p for g in param_groups for p in g["params"] if p.requires_grad]

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    if trunk_state is not None and trunk_state.get("scope") == scope and "optimizer" in trunk_state:
        opt.load_state_dict(trunk_state["optimizer"])
        for g, ov_lr in zip(opt.param_groups, override_lrs):
            if ov_lr is not None:
                g["base_lr"] = ov_lr
            g["lr"] = g["base_lr"]

    eval_keys = bank.select_eval_keys(eval_structures, np.random.default_rng(seed))
    pre_val = _eval_bank_keys(bank, eval_keys, bridge, decoder, dev)
    print(
        f"[pxd-continual beta] bank_train={len(bank.train_entries)} bank_val={len(bank.val_entries)} "
        f"eval_subset={len(eval_keys)} focus_batches={sorted(focus_set)} "
        f"prev_stable_steps={prev_steps} pre_val={pre_val:.4f}%",
        flush=True,
    )

    history = []

    # ==================== PHASE 1: WARMUP + STABLE (ASSIMILATE) ====================
    bridge.train(train_bridge)
    decoder.train(train_decoder)
    w_steps = max(0, min(warmup_steps, stable_steps))
    l1_acc = 0.0
    l1_cnt = 0
    for step in range(1, stable_steps + 1):
        w_mult = float(step) / float(max(1, w_steps)) if step <= w_steps else 1.0
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * w_mult

        keys = bank.draw_batch_keys(
            grad_accum,
            rng,
            focus_batches=focus_set,
            new_weight=new_weight,
            element_balance_power=0.25,
        )
        l1_step = _step_batch(
            bank, keys, bridge, decoder, opt, trainable_params,
            probes_per_step, importance_fraction, 0.25, 0.1, 1.0, rng, dev,
        )
        eff_decay = min(ema_decay, (1.0 + prev_steps + step) / (10.0 + prev_steps + step))
        _update_ema(ema_bridge, bridge, eff_decay)
        _update_ema(ema_student, decoder, eff_decay)
        l1_acc += l1_step
        l1_cnt += 1

        if step % max(1, eval_every) == 0 or step == stable_steps:
            val_live = _eval_bank_keys(bank, eval_keys, bridge, decoder, dev)
            bridge.train(train_bridge)
            decoder.train(train_decoder)
            history.append(dict(phase="stable", step=prev_steps + step, train_l1=l1_acc / l1_cnt, val_pct=val_live))
            print(
                f"[stable] step {step:4d}/{stable_steps} (tot {prev_steps + step}) | "
                f"train_l1={l1_acc / l1_cnt:.4f}% | val_live={val_live:.4f}%",
                flush=True,
            )
            l1_acc = 0.0
            l1_cnt = 0

    # Save WSD Stable Trunk BEFORE Cooldown decays LR to zero!
    total_stable = prev_steps + stable_steps
    trunk_path = Path(trunk_out)
    trunk_path.parent.mkdir(parents=True, exist_ok=True)
    trunk_payload = dict(
        bridge={k: v.detach().cpu() for k, v in bridge.state_dict().items()},
        student={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
        ema_bridge={k: v.detach().cpu() for k, v in ema_bridge.items()},
        ema_student={k: v.detach().cpu() for k, v in ema_student.items()},
        optimizer=opt.state_dict(),
        scope=scope,
        config=dict(base_cfg),
        total_stable_steps=total_stable,
        seen_batches=sorted(prev_batches | set(all_batches)),
        pxd_bridge_version=__version__,
    )
    tmp_trunk = trunk_path.with_suffix(trunk_path.suffix + ".tmp")
    torch.save(trunk_payload, tmp_trunk)
    tmp_trunk.replace(trunk_path)
    print(f"[pxd-continual beta] saved warm WSD trunk -> {trunk_path} (total_stable_steps={total_stable})", flush=True)

    # ==================== PHASE 2: UNIFORM FULL-BANK COOLDOWN (DECAY) -> RELEASE ====================
    post_ema_val = None
    if release_out is not None:
        l1_acc = 0.0
        l1_cnt = 0
        for c_step in range(1, max(0, cooldown_steps) + 1):
            prog = float(c_step) / float(max(1, cooldown_steps))
            c_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * c_mult

            # Uniform structure sampling across all training entries (new_weight=1.0, power=0.0)!
            keys = bank.draw_batch_keys(
                grad_accum, rng, focus_batches=None, new_weight=1.0, element_balance_power=0.0
            )
            bridge.train(train_bridge)
            decoder.train(train_decoder)
            l1_step = _step_batch(
                bank, keys, bridge, decoder, opt, trainable_params,
                probes_per_step, importance_fraction, 0.25, 0.1, 1.0, rng, dev,
            )
            eff_decay = min(ema_decay, (1.0 + total_stable + c_step) / (10.0 + total_stable + c_step))
            _update_ema(ema_bridge, bridge, eff_decay)
            _update_ema(ema_student, decoder, eff_decay)
            l1_acc += l1_step
            l1_cnt += 1

            if c_step % max(1, eval_every) == 0 or c_step == cooldown_steps:
                val_live = _eval_bank_keys(bank, eval_keys, bridge, decoder, dev)
                history.append(dict(phase="cooldown", step=c_step, train_l1=l1_acc / l1_cnt, val_pct=val_live))
                print(
                    f"[cooldown] step {c_step:4d}/{cooldown_steps} | "
                    f"train_l1={l1_acc / l1_cnt:.4f}% | val_live={val_live:.4f}%",
                    flush=True,
                )
                l1_acc = 0.0
                l1_cnt = 0

        # Evaluate EMA weights and export clean release checkpoint compatible with `pxd-predict --weights`
        bridge.load_state_dict(ema_bridge, strict=True)
        decoder.load_state_dict(ema_student, strict=True)
        post_ema_val = _eval_bank_keys(bank, eval_keys, bridge, decoder, dev)
        rel_path = Path(release_out)
        rel_path.parent.mkdir(parents=True, exist_ok=True)
        rel_ckpt = dict(
            bridge={k: v.detach().cpu() for k, v in ema_bridge.items()},
            student={k: v.detach().cpu() for k, v in ema_student.items()},
            config=dict(base_cfg),
            val_error_pct=post_ema_val,
            continual_info=dict(
                pxd_bridge_version=__version__,
                bank_structures=len(bank.entries),
                train_structures=len(bank.train_entries),
                val_structures=len(bank.val_entries),
                distinct_elements=len({z for e in bank.train_entries for z in e["elements"]}),
                batches=all_batches,
                total_stable_steps=total_stable,
                cooldown_steps=cooldown_steps,
                ema_decay=ema_decay,
                pre_val_pct=pre_val,
                post_ema_val_pct=post_ema_val,
            ),
        )
        tmp_rel = rel_path.with_suffix(rel_path.suffix + ".tmp")
        torch.save(rel_ckpt, tmp_rel)
        tmp_rel.replace(rel_path)
        print(
            f"[pxd-continual beta] RELEASE READY -> {rel_path} | "
            f"EMA val={post_ema_val:.4f}% (delta={post_ema_val - pre_val:+.4f} pp)",
            flush=True,
        )

    summary = dict(
        bank_structures=len(bank.entries),
        train_structures=len(bank.train_entries),
        val_structures=len(bank.val_entries),
        batches=all_batches,
        focus_batches=sorted(focus_set),
        total_stable_steps=total_stable,
        cooldown_steps=cooldown_steps if release_out is not None else 0,
        pre_val_pct=pre_val,
        post_ema_val_pct=post_ema_val,
        trunk_ckpt=str(trunk_path),
        release_ckpt=str(release_out) if release_out is not None else None,
        elapsed_seconds=round(time.time() - t0, 2),
        history=history,
    )
    trunk_path.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_bank_status(bank_dir: Path):
    entries = _load_bank_index(Path(bank_dir))
    by_batch: dict[str, int] = {}
    elems: set[int] = set()
    n_val = 0
    for e in entries:
        by_batch[e["batch"]] = by_batch.get(e["batch"], 0) + 1
        elems.update(e["elements"])
        if e.get("split", "auto") == "val":
            n_val += 1
    info = dict(
        bank_dir=str(bank_dir),
        total_structures=len(entries),
        train_structures=len(entries) - n_val,
        val_structures=n_val,
        distinct_elements=len(elems),
        batches=by_batch,
    )
    print(json.dumps(info, indent=2))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"PxD-Bridge {__version__} (continual beta)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. ingest
    p_in = sub.add_parser("ingest", help="Ingest VASP CHGCAR runs into a persistent mmap Sample Bank")
    p_in.add_argument("--bank", required=True, type=Path, help="Sample Bank directory")
    p_in.add_argument("--eqv3", required=True, type=Path, help="Upstream omat24_gradient.pt")
    p_in.add_argument("--batch-tag", default="batch", help="Tag for newly ingested batch (e.g. dft1616, b2026_12)")
    p_in.add_argument("--data-dir", type=Path, default=None, help="Directory of VASP subfolders")
    p_in.add_argument("--manifest", type=Path, default=None, help="JSON manifest of VASP runs")
    p_in.add_argument("--chgcar", nargs="+", type=Path, default=None)
    p_in.add_argument("--sad-chgcar", nargs="+", type=Path, default=None)
    p_in.add_argument("--potcar", nargs="+", type=Path, default=None)
    p_in.add_argument(
        "--import-cached-dir",
        nargs="+",
        type=Path,
        default=None,
        help="Import existing pre-cached folders containing geometry.npz + total.npy + sad.npy",
    )
    default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    p_in.add_argument("--val-probes", type=int, default=2048)
    p_in.add_argument("--val-fraction", type=float, default=0.02)
    p_in.add_argument("--seed", type=int, default=42)
    p_in.add_argument(
        "--device",
        default=default_dev,
        help=f"Execution device: 'cpu', 'cuda', or 'cuda:<index>' (default: {default_dev})",
    )

    # 2. train (WSD + EMA)
    p_tr = sub.add_parser("train", help="Run Warmup-Stable-Decay continual universal training + EMA release")
    p_tr.add_argument("--bank", required=True, type=Path, help="Sample Bank directory")
    p_tr.add_argument("--trunk-out", required=True, type=Path, help="Output WSD trunk checkpoint (saves live+EMA+AdamW)")
    p_tr.add_argument("--resume-trunk", type=Path, default=None, help="Resume from existing WSD trunk checkpoint")
    p_tr.add_argument("--base-weights", type=Path, default=None, help="Initial base weights if starting a new trunk")
    p_tr.add_argument("--release-out", "-o", type=Path, default=None, help="Optional release checkpoint exported after uniform full-bank cooldown")
    p_tr.add_argument("--scope", choices=["bridge", "joint", "decoder"], default="joint")
    p_tr.add_argument("--stable-steps", type=int, default=600)
    p_tr.add_argument("--cooldown-steps", type=int, default=200)
    p_tr.add_argument("--warmup-steps", type=int, default=40)
    p_tr.add_argument("--grad-accum", type=int, default=8)
    p_tr.add_argument("--probes", type=int, default=1024)
    p_tr.add_argument("--importance-fraction", type=float, default=0.5)
    p_tr.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Bridge/main LR (default: 5e-5, or inherited from --resume-trunk)",
    )
    p_tr.add_argument(
        "--decoder-lr",
        type=float,
        default=None,
        help="Decoder LR in joint scope (default: 8e-6, or inherited from --resume-trunk)",
    )
    p_tr.add_argument("--ema-decay", type=float, default=0.995)
    p_tr.add_argument("--focus-batch", nargs="+", default=None, help="Batch tag(s) to oversample during Stable phase (default: auto-detect unseen)")
    p_tr.add_argument("--new-weight", type=float, default=3.0, help="Sampling multiplier for focus batches during Stable phase")
    p_tr.add_argument("--eval-every", type=int, default=100)
    p_tr.add_argument("--eval-structures", type=int, default=256)
    p_tr.add_argument("--lru-size", type=int, default=256)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument(
        "--device",
        default=default_dev,
        help=f"Execution device: 'cpu', 'cuda', or 'cuda:<index>' (default: {default_dev})",
    )

    # 3. status
    p_st = sub.add_parser("status", help="Inspect Sample Bank summary")
    p_st.add_argument("--bank", required=True, type=Path)

    args = parser.parse_args()
    if args.cmd == "status":
        print_bank_status(args.bank)
        return

    try:
        dev_str = str(resolve_device(args.device))
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.cmd == "ingest":
        specs = []
        if args.manifest is not None:
            specs.extend(_load_manifest(args.manifest))
        if args.data_dir is not None:
            specs.extend(_discover_data_dir(args.data_dir))
        if args.chgcar:
            n = len(args.chgcar)
            sads = _resolve_list(args.sad_chgcar, n, "--sad-chgcar")
            pots = _resolve_list(args.potcar, n, "--potcar")
            for p, s, pot in zip(args.chgcar, sads, pots):
                if s is None and pot is None:
                    p_in.error("With --chgcar, supply either --sad-chgcar or --potcar for every file")
            specs.extend(
                SampleSpec(
                    name=p.parent.name or p.name, chgcar=p, sad_chgcar=s, potcar=pot
                )
                for p, s, pot in zip(args.chgcar, sads, pots)
            )
        specs = _disambiguate_specs(specs)
        precached = _discover_precached_dirs(args.import_cached_dir) if args.import_cached_dir else []
        if not specs and not precached:
            p_in.error("Supply at least one input source (--manifest, --data-dir, --chgcar, or --import-cached-dir)")
        ingest_to_bank(
            bank_dir=args.bank,
            eqv3_path=args.eqv3,
            specs=specs,
            precached=precached,
            batch_tag=args.batch_tag,
            val_probes=args.val_probes,
            val_fraction=args.val_fraction,
            seed=args.seed,
            device=dev_str,
        )
        return

    if args.cmd == "train":
        train_continual_wsd(
            bank_dir=args.bank,
            trunk_out=args.trunk_out,
            release_out=args.release_out,
            resume_trunk=args.resume_trunk,
            base_weights=args.base_weights,
            scope=args.scope,
            stable_steps=args.stable_steps,
            cooldown_steps=args.cooldown_steps,
            warmup_steps=args.warmup_steps,
            grad_accum=args.grad_accum,
            probes_per_step=args.probes,
            importance_fraction=args.importance_fraction,
            lr=args.lr,
            decoder_lr=args.decoder_lr,
            ema_decay=args.ema_decay,
            focus_batches=args.focus_batch,
            new_weight=args.new_weight,
            eval_every=args.eval_every,
            eval_structures=args.eval_structures,
            lru_size=args.lru_size,
            seed=args.seed,
            device=dev_str,
        )


if __name__ == "__main__":
    main()
