"""Predict the deformation density and, with an atomic reference, the total pseudo-density (NPZ or VASP CHGCAR)."""

import argparse
from pathlib import Path
import sys
import numpy as np
from ase import Atoms
from ase.io import read

from . import __version__
from .encoder import resolve_device
from .sad import (
    compute_sad_from_potcar,
    predict_eden_aug,
    read_reference_sad,
    write_chgcar,
)


def read_reference(path, atoms):
    return read_reference_sad(path, atoms)


def _is_chgcar_path(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(".npz"):
        return False
    return (
        name.startswith("chgcar")
        or name.endswith(".chgcar")
        or name.endswith(".chgcar.gz")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"PxD-Bridge {__version__}"
    )
    parser.add_argument(
        "structure", type=Path, help="Periodic geometry readable by ASE"
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output path: .npz archive or VASP CHGCAR / CHGCAR.gz (auto-detected, or set --format)",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "npz", "chgcar"],
        default="auto",
        help="Output format for positional output path (default: auto-detect from filename)",
    )
    parser.add_argument(
        "--chgcar-out",
        type=Path,
        default=None,
        help="Optional additional VASP CHGCAR(.gz) output path (e.g., when saving both .npz and CHGCAR)",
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
    parser.add_argument(
        "--normalize-nelect",
        action="store_true",
        help="Rescale total pseudo_density so its cell integral matches the exact SAD valence electron count",
    )
    parser.add_argument(
        "--aug-ckpt",
        type=Path,
        default=None,
        help="Optional EdenGNN-Uni_vasp_aug.ckpt to predict and append VASP PAW augmentation occupancies (requires --potcar)",
    )
    parser.add_argument(
        "--aug-config",
        type=Path,
        default=None,
        help="Optional YAML model config for --aug-ckpt (defaults to bundled eden-aug.yaml)",
    )
    parser.add_argument(
        "--lmix-max",
        type=int,
        default=6,
        help="Maximum angular momentum (LMAXMIX) for PAW augmentation occupancies (default: 6)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Execution device: 'cpu', 'cuda', or 'cuda:<index>' (default: cpu)",
    )
    args = parser.parse_args()

    try:
        dev_str = str(resolve_device(args.device))
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    out_fmt = (
        ("chgcar" if _is_chgcar_path(args.output) else "npz")
        if args.format == "auto"
        else args.format
    )
    want_chgcar = out_fmt == "chgcar" or args.chgcar_out is not None
    if args.normalize_nelect and args.potcar is None and args.sad_chgcar is None:
        parser.error("--normalize-nelect requires --potcar or --sad-chgcar")
    if args.aug_ckpt is not None:
        if args.potcar is None:
            parser.error("--aug-ckpt requires --potcar to parse the PAW projector basis")
        if not want_chgcar:
            parser.error("--aug-ckpt only applies when writing a VASP CHGCAR output")

    atoms = read(args.structure)
    sad = read_reference(args.sad_chgcar, atoms) if args.sad_chgcar else None
    if args.grid is None and sad is None:
        parser.error("Specify --grid or --sad-chgcar")
    shape = tuple(args.grid) if args.grid is not None else sad.shape
    if sad is not None and sad.shape != shape:
        parser.error("The input grid dimensions must match the SAD grid exactly")
    if args.potcar is not None:
        sad = compute_sad_from_potcar(atoms, shape, args.potcar)
    from .density import Predictor, prepare_atoms

    atoms_prepped = prepare_atoms(atoms)
    delta = Predictor(args.eqv3, dev_str, weights=args.weights).predict(
        atoms_prepped, shape
    )

    pseudo = None
    if sad is not None:
        pseudo = sad + delta
        if args.normalize_nelect:
            vol = abs(float(np.linalg.det(atoms_prepped.cell.array)))
            ne_sad = float(np.asarray(sad, dtype=np.float64).mean() * vol)
            ne_pred = float(np.asarray(pseudo, dtype=np.float64).mean() * vol)
            if ne_pred > 0.0:
                pseudo = (np.asarray(pseudo, dtype=np.float64) * (ne_sad / ne_pred)).astype(
                    np.float32
                )

    aug_list, nele_list = None, None
    if args.aug_ckpt is not None:
        aug_list, nele_list = predict_eden_aug(
            atoms_prepped,
            args.potcar,
            args.aug_ckpt,
            aug_config=args.aug_config,
            device=dev_str,
            lmix_max=args.lmix_max,
        )

    if out_fmt == "npz":
        fields = dict(
            deformation_density=delta,
            grid_shape=shape,
            cell=atoms_prepped.cell.array,
            atomic_numbers=atoms_prepped.numbers,
            positions=atoms_prepped.positions,
            units="electrons/angstrom^3",
        )
        if pseudo is not None:
            fields["pseudo_density"] = pseudo
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as f:
            np.savez_compressed(f, **fields)

    chg_targets = []
    if out_fmt == "chgcar":
        chg_targets.append(args.output)
    if args.chgcar_out is not None:
        chg_targets.append(args.chgcar_out)

    if chg_targets:
        if pseudo is None:
            print(
                "[pxd-predict] WARNING: writing deformation_density (rho - SAD) to CHGCAR "
                "because neither --potcar nor --sad-chgcar was supplied; pass --potcar "
                "for VASP ICHARG=1/11 total pseudo-density restarts.",
                file=sys.stderr,
            )
        field_to_write = pseudo if pseudo is not None else delta
        kind = "pseudo_density" if pseudo is not None else "deformation_density"
        aug_tag = " + EdenGNN-Uni PAW aug" if aug_list is not None else ""
        comment = f"PxD-Bridge v{__version__} {kind}{aug_tag}"
        for target in chg_targets:
            write_chgcar(
                target,
                atoms_prepped,
                field_to_write,
                aug_list=aug_list,
                nele_list=nele_list,
                comment=comment,
            )


def npz2chgcar_main():
    """Convert an existing PxD-Bridge prediction .npz archive into a VASP CHGCAR(.gz)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"PxD-Bridge {__version__}"
    )
    parser.add_argument("input_npz", type=Path, help="Input NPZ written by pxd-predict")
    parser.add_argument("output_chgcar", type=Path, help="Output VASP CHGCAR or CHGCAR.gz")
    parser.add_argument(
        "--field",
        choices=["auto", "pseudo", "deformation"],
        default="auto",
        help="Density field to export (default: pseudo_density if present, else deformation_density)",
    )
    parser.add_argument(
        "--comment",
        type=str,
        default=None,
        help="Optional first-line CHGCAR header comment",
    )
    args = parser.parse_args()

    with np.load(args.input_npz, allow_pickle=False) as data:
        if args.field == "pseudo":
            if "pseudo_density" not in data:
                parser.error(
                    "Input NPZ does not contain pseudo_density (re-run pxd-predict with --potcar or --sad-chgcar)"
                )
            key = "pseudo_density"
        elif args.field == "deformation":
            key = "deformation_density"
        else:
            key = "pseudo_density" if "pseudo_density" in data else "deformation_density"
        density = np.asarray(data[key], dtype=np.float64)
        atoms = Atoms(
            numbers=data["atomic_numbers"],
            positions=data["positions"],
            cell=data["cell"],
            pbc=True,
        )
    comment = args.comment or f"PxD-Bridge v{__version__} {key}"
    write_chgcar(args.output_chgcar, atoms, density, comment=comment)


if __name__ == "__main__":
    main()
