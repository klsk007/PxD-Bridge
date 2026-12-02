"""Predict the deformation density and, with an atomic reference, the total pseudo-density."""

import argparse
from pathlib import Path
import numpy as np
from ase.io import read

from . import __version__
from .sad import compute_sad_from_potcar, read_reference_sad


def read_reference(path, atoms):
    return read_reference_sad(path, atoms)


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
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional custom/fine-tuned PxD-Bridge checkpoint (.pt); defaults to bundled v2.0.0",
    )
    parser.add_argument("--grid", type=int, nargs=3, metavar=("NX", "NY", "NZ"))
    ref_group = parser.add_mutually_exclusive_group()
    ref_group.add_argument(
        "--sad-chgcar",
        type=Path,
        help="Optional matched superposition of atomic densities CHGCAR(.gz)",
    )
    ref_group.add_argument(
        "--potcar",
        type=Path,
        help="Optional VASP PAW POTCAR to compute matched SAD automatically on --grid",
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
    if args.potcar is not None:
        sad = compute_sad_from_potcar(atoms, shape, args.potcar)
    from .density import Predictor

    delta = Predictor(args.eqv3, args.device, weights=args.weights).predict(
        atoms, shape
    )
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
