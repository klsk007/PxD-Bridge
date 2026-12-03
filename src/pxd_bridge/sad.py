"""PAW superposition of atomic densities (SAD) and fast VASP CHGCAR(.gz) I/O."""

import gzip
import itertools
import math
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.vasp import VaspChargeDensity
from ase.data import atomic_numbers
from scipy.fft import fftfreq, irfftn, rfftfreq
from scipy.interpolate import CubicSpline


def _parse_single_potcar_block(lines):
    """Extract (atomic_number, CubicSpline) from one VASP PAW POTCAR dataset block."""
    symbol = None
    for line in lines[:25]:
        m = re.search(r"VRHFIN\s*=\s*([A-Za-z]{1,2})\s*:", line)
        if m:
            symbol = m.group(1)
            break
    if symbol is None:
        # Fallback to first header token, e.g. 'PAW_PBE Si 05Jan2001' or 'PAW_PBE W_pv ...'
        for line in lines[:5]:
            toks = line.split()
            if len(toks) >= 2 and toks[0].upper().startswith(("PAW", "US")):
                symbol = toks[1].split("_")[0]
                break
    if symbol is None or symbol not in atomic_numbers:
        raise ValueError(f"Could not determine element symbol from POTCAR block header: {lines[:3]}")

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
    return atomic_numbers[symbol], spline


def parse_potcar_splines(potcar_path):
    """Parse a single- or multi-species VASP PAW POTCAR into {Z: CubicSpline}."""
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
    splines = {}
    for blk in blocks:
        z, sp = _parse_single_potcar_block(blk)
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


def compute_sad_from_potcar(atoms, shape, potcar_path):
    """Compute matched PAW SAD (e/Å³) for an ASE Atoms object on the given FFT grid."""
    splines = parse_potcar_splines(potcar_path)
    frac = atoms.get_scaled_positions(wrap=True)
    return atomic_superposition(atoms.cell.array, frac, atoms.numbers, shape, splines)


def read_chgcar(path):
    """Fast reader for plain or gzipped VASP CHGCAR files.

    Returns (atoms, density_e_per_A3) where density is float32 with shape (Nx, Ny, Nz).
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="latin1") as f:
        _comment = next(f)
        scale = float(next(f).split()[0])
        lat = np.array([list(map(float, next(f).split()[:3])) for _ in range(3)], dtype=np.float64)
        if scale < 0:
            vol_raw = abs(float(np.linalg.det(lat)))
            eff_scale = ((-scale) / vol_raw) ** (1.0 / 3.0)
        else:
            eff_scale = scale
        lat = lat * eff_scale
        line5 = next(f).split()
        # VASP 5+ has element symbols on line 5, counts on line 6
        try:
            counts = list(map(int, line5))
            raise ValueError(f"VASP4-style CHGCAR without element symbols is unsupported: {path}")
        except ValueError as exc:
            if "VASP4-style" in str(exc):
                raise
            symbols = line5
            counts = list(map(int, next(f).split()))
        if len(symbols) != len(counts):
            raise ValueError(f"Species/count mismatch in {path}: {symbols} vs {counts}")
        numbers = [atomic_numbers[s] for s, c in zip(symbols, counts) for _ in range(c)]
        natoms = len(numbers)

        coord_line = next(f)
        if coord_line.lstrip().lower().startswith("s"):
            coord_line = next(f)
        is_direct = coord_line.lstrip().lower().startswith("d")
        is_cart = coord_line.lstrip().lower().startswith(("c", "k"))
        if not (is_direct or is_cart):
            raise ValueError(f"Unexpected coordinate mode in {path}: {coord_line!r}")
        coords = np.array(
            [list(map(float, next(f).split()[:3])) for _ in range(natoms)],
            dtype=np.float64,
        )
        if is_direct:
            atoms = Atoms(numbers=numbers, scaled_positions=coords, cell=lat, pbc=True)
        else:
            coords = coords * eff_scale
            atoms = Atoms(numbers=numbers, positions=coords, cell=lat, pbc=True)

        line = next(f)
        while not line.strip():
            line = next(f)
        shape = tuple(map(int, line.split()[:3]))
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
    path = Path(path)
    if path.suffix == ".gz":
        source, density = read_chgcar(path)
    else:
        data = VaspChargeDensity(str(path))
        if len(data.chg) != 1:
            raise ValueError(
                "Expected a single-structure atomic superposition in the reference CHGCAR"
            )
        source = data.atoms[0]
        density = np.asarray(data.chg[0], dtype=np.float32)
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
