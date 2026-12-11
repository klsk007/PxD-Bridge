"""PAW superposition of atomic densities (SAD), PAW augmentation helpers, and fast VASP CHGCAR(.gz) I/O."""

from collections import defaultdict
import gzip
import itertools
import math
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from scipy.fft import fftfreq, irfftn, rfftfreq
from scipy.interpolate import CubicSpline


def _clean_vasp_species_symbol(token: str) -> str:
    """Normalize VASP species tokens (e.g. 'Na_pv/6a2f546d', 'W_sv', 'H.5', 'H1.5') to standard element symbols."""
    base = token.strip().split("/")[0].split("_")[0]
    m = re.match(r"^([A-Za-z]{1,2})(?:[0-9.]*)$", base)
    if m:
        sym = m.group(1).capitalize()
        if sym in atomic_numbers:
            return sym
    if base in atomic_numbers:
        return base
    raise ValueError(f"Unrecognized VASP element symbol token: {token!r}")


def _potcar_block_z(lines) -> int:
    symbol = None
    for line in lines[:25]:
        m = re.search(r"VRHFIN\s*=\s*([A-Za-z]{1,2})[^:]*:", line)
        if m:
            cand = m.group(1).capitalize()
            if cand in atomic_numbers:
                symbol = cand
                break
    if symbol is None:
        # Fallback to first header token, e.g. 'PAW_PBE Si 05Jan2001', 'PAW_PBE W_pv ...', or 'PAW_PBE H.5 ...'
        for line in lines[:5]:
            toks = line.split()
            if len(toks) >= 2 and toks[0].upper().startswith(("PAW", "US")):
                try:
                    symbol = _clean_vasp_species_symbol(toks[1])
                    break
                except ValueError:
                    pass
    if symbol is None or symbol not in atomic_numbers:
        raise ValueError(
            f"Could not determine element symbol from POTCAR block header: {lines[:3]}"
        )
    return atomic_numbers[symbol]


def _parse_single_potcar_block(lines):
    """Extract (atomic_number, CubicSpline) from one VASP PAW POTCAR dataset block."""
    z_num = _potcar_block_z(lines)
    symbol = chemical_symbols[z_num]

    stripped = [s.strip() for s in lines]
    i_charge = stripped.index("atomic pseudo charge-density")
    i_nonloc = stripped.index("Non local Part", i_charge)
    vals = np.fromstring(" ".join(stripped[i_charge + 1 : i_nonloc - 1]), sep=" ")
    if len(vals) != 1000:
        raise ValueError(f"Expected 1000 radial points for {symbol}, got {len(vals)}")
    i_local = stripped.index("local part")
    gmax = float(stripped[i_local + 1])
    spline = CubicSpline(
        np.arange(1001) * gmax / 1000.0,
        np.r_[vals, 0.0],
        bc_type=((1, 0.0), (1, 0.0)),
        extrapolate=False,
    )
    return z_num, spline


def _parse_potcar_spline_blocks(potcar_path):
    """Parse a VASP PAW POTCAR into an ordered list of (Z, CubicSpline) blocks."""
    return [_parse_single_potcar_block(blk) for blk in _split_potcar_blocks(potcar_path)]


def parse_potcar_splines(potcar_path):
    """Parse a single- or multi-species VASP PAW POTCAR into {Z: CubicSpline}."""
    blocks = _parse_potcar_spline_blocks(potcar_path)
    splines = {}
    for z, sp in blocks:
        if z in splines and not np.allclose(splines[z].c, sp.c, rtol=1e-12, atol=1e-12):
            raise ValueError(
                f"POTCAR {potcar_path} contains multiple distinct PAW blocks for Z={z} "
                f"({chemical_symbols[z]}); use compute_sad_from_potcar for species-ordered evaluation"
            )
        splines[z] = sp
    return splines


def atomic_superposition(cell, frac, numbers, shape, splines):
    """Exact reciprocal-space PAW superposition of atomic densities in e/Å³."""
    cell = np.asarray(cell, dtype=np.float64)
    frac = np.asarray(frac, dtype=np.float64)
    numbers = np.asarray(numbers, dtype=int)
    shape = tuple(int(s) for s in shape)
    missing = set(numbers.tolist()) - set(splines.keys())
    if missing:
        raise ValueError(f"POTCAR splines missing atomic numbers: {sorted(missing)}")

    ax = [np.rint(fftfreq(n) * n) for n in shape[:2]] + [
        np.rint(rfftfreq(shape[-1]) * shape[-1])
    ]
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    j, k = np.meshgrid(ax[1], ax[2], indexing="ij")
    coeff = np.zeros((shape[0], *j.shape), dtype=np.complex128)
    for z in np.unique(numbers):
        form = splines[int(z)]
        xyz = frac[numbers == z]
        tx, ty, tz = [np.exp(-2j * np.pi * q[:, None] * px) for q, px in zip(ax, xyz.T)]
        for i, x in enumerate(ax[0]):
            ks = x * reciprocal[0] + j[..., None] * reciprocal[1] + k[..., None] * reciprocal[2]
            phase = np.einsum("a,ya,za->yz", tx[i], ty, tz, optimize=False)
            coeff[i] += np.nan_to_num(form(np.linalg.norm(ks, axis=-1))) * phase
    vol = abs(float(np.linalg.det(cell)))
    sad = irfftn(coeff, s=shape, axes=(0, 1, 2)) * (math.prod(shape) / vol)
    return sad.astype(np.float32)


def _group_species_blocks(atoms) -> list[tuple[int, np.ndarray]]:
    """Group atomic indices into species blocks, preserving explicit multi-block VASP headers (e.g. Ga N H.75 H1.25)."""
    nums = np.asarray(atoms.numbers, dtype=int).tolist()
    explicit = getattr(atoms, "info", {}).get("vasp_species_blocks")
    if explicit:
        expanded = [int(z_val) for z_val, cnt in explicit for _ in range(int(cnt))]
        if expanded == nums:
            runs = []
            pos = 0
            for z_val, cnt in explicit:
                c = int(cnt)
                if c > 0:
                    runs.append((int(z_val), np.arange(pos, pos + c, dtype=int)))
                    pos += c
            return runs
    runs = []
    pos = 0
    for z_val, grp in itertools.groupby(nums):
        cnt = len(list(grp))
        runs.append((int(z_val), np.arange(pos, pos + cnt, dtype=int)))
        pos += cnt
    return runs


def compute_sad_from_potcar(atoms, shape, potcar_path):
    """Compute matched PAW SAD (e/Å³) for an ASE Atoms object on the given FFT grid."""
    blocks = _parse_potcar_spline_blocks(potcar_path)
    frac = atoms.get_scaled_positions(wrap=True)
    runs = _group_species_blocks(atoms)
    if len(blocks) == len(runs) and [b[0] for b in blocks] == [r[0] for r in runs]:
        # Evaluate block-by-block so multi-potential POTCARs (e.g. H.75 + H1.25) use exact per-group splines.
        group_ids = np.empty(len(atoms), dtype=int)
        block_splines = {}
        for g_idx, ((_, sp), (_, idxs)) in enumerate(zip(blocks, runs), start=1):
            group_ids[idxs] = g_idx
            block_splines[g_idx] = sp
        return atomic_superposition(atoms.cell.array, frac, group_ids, shape, block_splines)
    splines = parse_potcar_splines(potcar_path)
    return atomic_superposition(atoms.cell.array, frac, atoms.numbers, shape, splines)


def _strip_vasp_comment(line: str) -> str:
    """Strip inline VASP comments introduced by `!`, `#`, or `%`."""
    for sep in ("!", "#", "%"):
        idx = line.find(sep)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _read_vasp_header_from_stream(f, path: Path) -> tuple[Atoms, np.ndarray]:
    """Parse the VASP5 structure header from an open text stream without reading the volumetric grid."""
    _comment = next(f)
    scale_tokens = [float(x) for x in _strip_vasp_comment(next(f)).split()]
    lat = np.array(
        [list(map(float, _strip_vasp_comment(next(f)).split()[:3])) for _ in range(3)],
        dtype=np.float64,
    )
    if len(scale_tokens) == 1:
        scale = scale_tokens[0]
        if scale == 0.0:
            raise ValueError(f"Zero lattice scale factor in {path}")
        if scale < 0.0:
            vol_raw = abs(float(np.linalg.det(lat)))
            s_val = ((-scale) / vol_raw) ** (1.0 / 3.0)
        else:
            s_val = scale
        scale_vec = np.array([s_val, s_val, s_val], dtype=np.float64)
    elif len(scale_tokens) == 3:
        scale_vec = np.asarray(scale_tokens, dtype=np.float64)
        if (scale_vec <= 0.0).any():
            raise ValueError(
                f"Three-component VASP scale factors must all be positive in {path}: {scale_tokens}"
            )
    else:
        raise ValueError(
            f"Expected 1 or 3 scale factors on line 2 of {path}, got {len(scale_tokens)}"
        )
    lat = lat * scale_vec[None, :]
    line5 = _strip_vasp_comment(next(f)).split()
    # VASP 5+ has element symbols on line 5, counts on line 6
    try:
        counts = list(map(int, line5))
        raise ValueError(f"VASP4-style CHGCAR without element symbols is unsupported: {path}")
    except ValueError as exc:
        if "VASP4-style" in str(exc):
            raise
        symbols = [_clean_vasp_species_symbol(tok) for tok in line5]
        counts = list(map(int, _strip_vasp_comment(next(f)).split()))
    if len(symbols) != len(counts):
        raise ValueError(f"Species/count mismatch in {path}: {symbols} vs {counts}")
    numbers = [atomic_numbers[s] for s, c in zip(symbols, counts) for _ in range(c)]
    natoms = len(numbers)

    coord_line = _strip_vasp_comment(next(f))
    if coord_line.lower().startswith("s"):
        coord_line = _strip_vasp_comment(next(f))
    is_direct = coord_line.lower().startswith("d")
    is_cart = coord_line.lower().startswith(("c", "k"))
    if not (is_direct or is_cart):
        raise ValueError(f"Unexpected coordinate mode in {path}: {coord_line!r}")
    coords = np.array(
        [list(map(float, _strip_vasp_comment(next(f)).split()[:3])) for _ in range(natoms)],
        dtype=np.float64,
    )
    if is_direct:
        atoms = Atoms(numbers=numbers, scaled_positions=coords, cell=lat, pbc=True)
    else:
        coords = coords * scale_vec[None, :]
        atoms = Atoms(numbers=numbers, positions=coords, cell=lat, pbc=True)
    atoms.info["vasp_species_blocks"] = [
        (int(atomic_numbers[s]), int(c)) for s, c in zip(symbols, counts)
    ]
    return atoms, lat


def read_chgcar_header(path) -> Atoms:
    """Fast structure-only reader for plain or gzipped VASP CHGCAR/POSCAR headers (skips volumetric grid)."""
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="latin1") as f:
        atoms, _ = _read_vasp_header_from_stream(f, path)
    return atoms


def read_chgcar(path):
    """Fast reader for plain or gzipped VASP CHGCAR files.

    Returns (atoms, density_e_per_A3) where density is float32 with shape (Nx, Ny, Nz).
    """
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="latin1") as f:
        atoms, lat = _read_vasp_header_from_stream(f, path)

        line = next(f)
        while not _strip_vasp_comment(line):
            line = next(f)
        shape = tuple(map(int, _strip_vasp_comment(line).split()[:3]))
        n = math.prod(shape)
        if len(shape) != 3 or n <= 0:
            raise ValueError(f"Invalid FFT grid shape {shape} in {path}")
        raw = np.fromiter(
            itertools.chain.from_iterable(l.split() for l in f),
            dtype=np.float64,
            count=n,
        )
        if raw.size != n or not np.isfinite(raw).all():
            raise ValueError(f"Incomplete or nonfinite CHGCAR grid in {path}")
    vol = abs(float(np.linalg.det(lat)))
    density = (raw.reshape(shape, order="F") / vol).astype(np.float32)
    return atoms, density


def read_reference_sad(path, atoms):
    """Read a precomputed SAD CHGCAR(.gz) and verify geometry match with atoms."""
    source, density = read_chgcar(path)
    if not np.array_equal(source.numbers, atoms.numbers) or not np.allclose(
        source.cell.array, atoms.cell.array, atol=1e-5, rtol=0
    ):
        raise ValueError(
            "Reference and input must have the same cell, elements and atom order"
        )
    offsets = atoms.get_scaled_positions() - source.get_scaled_positions()
    if (
        np.max(np.linalg.norm((offsets - np.rint(offsets)) @ atoms.cell.array, axis=1))
        > 1e-5
    ):
        raise ValueError("Atomic coordinates in the reference and input differ")
    if not np.isfinite(density).all():
        raise ValueError("Nonfinite atomic-reference density")
    return density


def _split_potcar_blocks(potcar_path):
    """Split a single- or multi-species VASP PAW POTCAR into per-element line lists."""
    path = Path(potcar_path)
    text = path.read_text(encoding="latin1")
    blocks = []
    cur = []
    for line in text.splitlines():
        cur.append(line)
        if line.strip().startswith("End of Dataset"):
            blocks.append(cur)
            cur = []
    if not blocks and cur:
        blocks.append(cur)
    if not blocks:
        raise ValueError(f"No PAW datasets found in {path}")
    return blocks


AUG_BASIS = (0, 0, 0, 1, 1, 2, 2, 3, 3)


def _init_aug_i1i2_idx(basis=AUG_BASIS):
    """Build onsite direct-product offset table matching EdenGNN's init_e3nn_irreps."""
    n = len(basis)
    idx = [[0] * n for _ in range(n)]
    count = 0
    for i, l_i in enumerate(basis):
        for j in range(i, n):
            l_j = basis[j]
            idx[i][j] = count
            idx[j][i] = count
            for lmain in range(abs(l_j - l_i), l_i + l_j + 1, 2):
                count += 2 * lmain + 1
    return idx, count


_I1I2_IDX, _LEN_AUG_TENSOR = _init_aug_i1i2_idx()


def _parse_potcar_paw_basis_blocks(potcar_path):
    """Parse ordered PAW projector basis blocks [(Z, basis_entry), ...] from a VASP POTCAR."""
    positions = defaultdict(list)
    for index, l_val in enumerate(AUG_BASIS):
        positions[l_val].append(index)

    blocks = []
    for blk in _split_potcar_blocks(potcar_path):
        z = _potcar_block_z(blk)
        angular_momenta = []
        for idx, line in enumerate(blk):
            if "Non local Part" in line and idx + 1 < len(blk):
                l_val, n_proj = map(int, blk[idx + 1].split()[:2])
                angular_momenta.extend([l_val] * n_proj)
        used = defaultdict(int)
        indices = []
        for l_val in angular_momenta:
            if l_val not in positions or used[l_val] >= len(positions[l_val]):
                raise ValueError(
                    f"POTCAR block Z={z} ({chemical_symbols[z]}) has PAW projector angular momenta "
                    f"{angular_momenta}, exceeding EdenGNN-Uni's supported AUG_BASIS {AUG_BASIS} "
                    f"(max 3s, 2p, 2d, 2f projectors; standard VASP PAW_PBE potentials required)"
                )
            indices.append(positions[l_val][used[l_val]])
            used[l_val] += 1
        n_aug = sum(
            2 * lmain + 1
            for i, l_i in enumerate(angular_momenta)
            for l_j in angular_momenta[i:]
            for lmain in range(abs(l_i - l_j), l_i + l_j + 1, 2)
        )
        blocks.append(
            (
                z,
                {
                    "angular_momenta": angular_momenta,
                    "indices": indices,
                    "n_aug": n_aug,
                },
            )
        )
    return blocks


def parse_potcar_paw_basis(potcar_path):
    """Parse PAW projector angular momenta and occupancy lengths from a VASP POTCAR."""
    blocks = _parse_potcar_paw_basis_blocks(potcar_path)
    basis = {}
    for z, entry in blocks:
        if z in basis and basis[z]["angular_momenta"] != entry["angular_momenta"]:
            raise ValueError(
                f"POTCAR {potcar_path} contains multiple distinct PAW projector bases for Z={z} "
                f"({chemical_symbols[z]})"
            )
        basis[z] = entry
    return basis


def irreps_to_vasp_aug(aug_tensor_list, numbers, paw_basis, lmix_max=6):
    """Convert EdenGNN onsite augmentation irreps tensors to VASP CHGCAR occupancy blocks."""
    aug_list = []
    nele_list = []
    for atom_idx, z_atom in enumerate(np.asarray(numbers, dtype=int).tolist()):
        if z_atom not in paw_basis:
            raise ValueError(f"PAW basis from POTCAR missing atomic number {z_atom}")
        aug_tensor = np.asarray(aug_tensor_list[atom_idx], dtype=np.float64)
        aug_basis_idx = paw_basis[z_atom]["indices"]
        aug_vasp = np.zeros(paw_basis[z_atom]["n_aug"], dtype=np.float64)
        ibase = 0
        for i, li_idx in enumerate(aug_basis_idx):
            for lj_idx in aug_basis_idx[i:]:
                li = AUG_BASIS[li_idx]
                lj = AUG_BASIS[lj_idx]
                start = _I1I2_IDX[li_idx][lj_idx]
                l_min = abs(li - lj)
                l_max = min(abs(li + lj), int(lmix_max))
                jbase = 0
                for lmain in range(l_min, l_max + 1, 2):
                    width = 2 * lmain + 1
                    aug_vasp[ibase + jbase : ibase + jbase + width] = aug_tensor[
                        start + jbase : start + jbase + width
                    ]
                    jbase += width
                for lmain in range(l_min, abs(li + lj) + 1, 2):
                    ibase += 2 * lmain + 1
        aug_list.extend(aug_vasp.tolist())
        nele_list.append(len(aug_vasp))
    return aug_list, nele_list


def predict_eden_aug(
    atoms,
    potcar_path,
    aug_ckpt,
    *,
    aug_config=None,
    device="cpu",
    lmix_max=6,
):
    """Predict VASP PAW augmentation occupancies with an optional EdenGNN-Uni aug checkpoint.

    Returns ``(aug_list, nele_list)`` ready for :func:`write_chgcar`.
    """
    import torch
    from omegaconf import OmegaConf
    from torch_geometric.data import Data
    from vesin import NeighborList
    from edengnn.model.model import EfficientDensity

    paw_blocks = _parse_potcar_paw_basis_blocks(potcar_path)
    runs = _group_species_blocks(atoms)
    if len(paw_blocks) == len(runs) and [b[0] for b in paw_blocks] == [r[0] for r in runs]:
        paw_basis = {}
        basis_keys = np.empty(len(atoms), dtype=int)
        for g_idx, ((_, entry), (_, idxs)) in enumerate(zip(paw_blocks, runs), start=1):
            paw_basis[g_idx] = entry
            basis_keys[idxs] = g_idx
    else:
        paw_basis = parse_potcar_paw_basis(potcar_path)
        basis_keys = np.asarray(atoms.numbers, dtype=np.int64)
    cfg_path = (
        Path(aug_config)
        if aug_config is not None
        else Path(__file__).parent / "data" / "eden-aug.yaml"
    )
    loaded_cfg = OmegaConf.load(cfg_path)
    model_cfg = loaded_cfg.model if "model" in loaded_cfg else loaded_cfg
    dev = torch.device(device)
    model = EfficientDensity(model_cfg)
    raw = torch.load(Path(aug_ckpt), map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    cleaned = {
        (k[len("model.") :] if k.startswith("model.") else k): v for k, v in sd.items()
    }
    model.load_state_dict(cleaned, strict=True)
    model.to(dev).eval().requires_grad_(False)

    pos = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    z = np.asarray(atoms.numbers, dtype=np.int64)
    cutoff = float(model_cfg.atom.edge.cutoff)
    edge_index, edge_vec, cell_shift = NeighborList(
        cutoff=cutoff, full_list=True
    ).compute(points=pos, box=cell, periodic=True, quantities="PDS")
    nbr_shift = cell_shift @ cell
    graph = Data(
        z=torch.tensor(z, dtype=torch.long, device=dev),
        cell=torch.tensor(cell, dtype=torch.float32, device=dev),
        pos=torch.tensor(pos, dtype=torch.float32, device=dev),
        edge_index=torch.tensor(edge_index.T.copy(), dtype=torch.long, device=dev),
        edge_vec_atoms=torch.tensor(edge_vec.copy(), dtype=torch.float32, device=dev),
        nbr_shift=torch.tensor(nbr_shift.copy(), dtype=torch.float32, device=dev),
    )
    with torch.no_grad():
        aug_tensor = model(graph)["aug_tensor"].detach().cpu().numpy()
    return irreps_to_vasp_aug(aug_tensor, basis_keys, paw_basis, lmix_max=lmix_max)


def write_chgcar(
    path,
    atoms,
    density,
    *,
    aug_list=None,
    nele_list=None,
    comment="CHGCAR generated by PxD-Bridge",
    compresslevel=3,
):
    """Write a VASP5 CHGCAR (or gzip-compressed CHGCAR.gz) from a 3D density in e/Å³.

    Matches VASP / EdenGNN Fortran column-major ordering (``(density * V).flatten(order='F')``),
    5 values per line, with optional PAW ``augmentation occupancies`` blocks appended.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 3:
        raise ValueError(f"Expected 3D density array, got shape {density.shape}")
    if not np.isfinite(density).all():
        raise ValueError("Cannot write CHGCAR with nonfinite density values")
    if (aug_list is None) != (nele_list is None):
        raise ValueError("Supply both aug_list and nele_list, or neither")

    clean_comment = " ".join(str(comment).splitlines()).strip() or "CHGCAR generated by PxD-Bridge"
    clean_comment = clean_comment.encode("latin1", errors="replace").decode("latin1")

    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    vol = abs(float(np.linalg.det(cell)))
    frac = atoms.get_scaled_positions(wrap=True)
    runs = _group_species_blocks(atoms)
    species_counts = [(chemical_symbols[z_val], len(idxs)) for z_val, idxs in runs]
    n1, n2, n3 = density.shape

    with tempfile.NamedTemporaryFile(
        dir=str(dst.parent), delete=False, suffix=".chg.tmp"
    ) as tf:
        tmp_path = Path(tf.name)

    try:
        with tmp_path.open("w", encoding="latin1", newline="\n") as f:
            f.write(f"{clean_comment}\n1.0\n")
            for vec in cell:
                f.write(" ".join(f"{val:.16f}" for val in vec) + "\n")
            f.write(" ".join(sym for sym, _ in species_counts) + "\n")
            f.write(" ".join(str(cnt) for _, cnt in species_counts) + "\nDirect\n")
            for coord in frac:
                f.write(" ".join(f"{val:.16f}" for val in coord) + "\n")
            f.write(f"\n{n1} {n2} {n3}\n")

            arr = (density * vol).flatten(order="F")
            n_full = (len(arr) // 5) * 5
            if n_full:
                rows = arr[:n_full].reshape(-1, 5)
                f.writelines(
                    " " + " ".join(f"{v:17.11E}" for v in row) + "\n" for row in rows
                )
            if n_full < len(arr):
                f.write(
                    " " + " ".join(f"{v:17.11E}" for v in arr[n_full:]) + "\n"
                )

            if aug_list is not None and nele_list is not None:
                aug_arr = np.asarray(aug_list, dtype=np.float64).ravel()
                nele_arr = [int(x) for x in nele_list]
                if len(nele_arr) != len(atoms):
                    raise ValueError(
                        f"nele_list length {len(nele_arr)} != natoms {len(atoms)}"
                    )
                if sum(nele_arr) != len(aug_arr):
                    raise ValueError(
                        f"aug_list length {len(aug_arr)} != sum(nele_list) {sum(nele_arr)}"
                    )
                base = 0
                for ia, nele in enumerate(nele_arr, start=1):
                    f.write(f"augmentation occupancies{ia:4d}{nele:4d}\n")
                    chunk = aug_arr[base : base + nele]
                    for i in range(0, nele, 5):
                        vals = chunk[i : i + 5]
                        f.write(
                            " " + " ".join(f"{v:14.7E}" for v in vals) + "\n"
                        )
                    base += nele

        if dst.suffix.lower() == ".gz":
            tmp_gz = dst.with_name(dst.name + ".tmp")
            try:
                with tmp_path.open("rb") as src, gzip.open(
                    tmp_gz, "wb", compresslevel=compresslevel
                ) as out:
                    shutil.copyfileobj(src, out)
                tmp_gz.replace(dst)
            finally:
                if tmp_gz.exists():
                    tmp_gz.unlink()
            tmp_path.unlink()
        else:
            tmp_path.replace(dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dst
