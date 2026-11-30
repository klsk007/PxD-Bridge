"""Predict the deformation density and, with an atomic reference, the total pseudo-density."""

import argparse
from pathlib import Path
import numpy as np
from ase.io import read
from ase.calculators.vasp import VaspChargeDensity

from . import __version__


def read_reference(path, atoms):
    data = VaspChargeDensity(str(path))
    if len(data.chg) != 1:
        raise ValueError(
            "Expected a single-structure atomic superposition in the reference CHGCAR"
        )
    source = data.atoms[0]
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
    density = data.chg[0]  # ASE converts the VASP volume-scaled block to e/Å³.
    if not np.isfinite(density).all():
        raise ValueError("Nonfinite atomic-reference density")
    return density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"PxD-Bridge {__version__}"
    )
    parser.add_argument(
        "structure", type=Path, help="Periodic geometry readable by ASE"
    )
    parser.add_argument(
        "output", type=Path, help="Output NPZ, with arrays indexed [i,j,k]"
    )
    parser.add_argument(
        "--eqv3", required=True, type=Path, help="Upstream omat24_gradient.pt"
    )
    parser.add_argument("--grid", type=int, nargs=3, metavar=("NX", "NY", "NZ"))
    parser.add_argument(
        "--sad-chgcar",
        type=Path,
        help="Optional matched superposition of atomic densities",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    atoms = read(args.structure)
    sad = read_reference(args.sad_chgcar, atoms) if args.sad_chgcar else None
    if args.grid is None and sad is None:
        parser.error("Specify --grid or --sad-chgcar")
    shape = tuple(args.grid) if args.grid is not None else sad.shape
    if sad is not None and sad.shape != shape:
        parser.error("The input grid dimensions must match the SAD grid exactly")
    from .density import Predictor

    delta = Predictor(args.eqv3, args.device).predict(atoms, shape)
    fields = dict(
        deformation_density=delta,
        grid_shape=shape,
        cell=atoms.cell.array,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        units="electrons/angstrom^3",
    )
    if sad is not None:
        fields["pseudo_density"] = sad + delta
    with args.output.open("wb") as f:
        np.savez_compressed(f, **fields)


if __name__ == "__main__":
    main()
