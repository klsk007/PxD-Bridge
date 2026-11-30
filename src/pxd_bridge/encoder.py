"""Read natural-parity atom features from the original, frozen EqV3 OMat-G."""

import hashlib
from pathlib import Path

from ase import Atoms
import numpy as np
import torch

OMAT_SHA256 = "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b"
MODEL_SHA256 = "b73c86f37118e56a3fcc6971804a4b0c7304d307b585c11f992f045f4fbdea7c"


def verify_weights(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {path}. Expected {expected}."
        )


class Encoder:
    def __init__(self, path, device):
        from fairchem.core import OCPCalculator
        from fairchem.core.datasets import data_list_collater

        verify_weights(path, OMAT_SHA256)
        self.device = torch.device(device)
        self.collate = data_list_collater
        self.calc = OCPCalculator(
            checkpoint_path=str(path), cpu=self.device.type == "cpu", seed=0
        )
        trainer = self.calc.trainer
        trainer.scaler = None
        if trainer.ema is not None:
            trainer.ema.copy_to()
        self.model = trainer._unwrapped_model.eval().requires_grad_(False)
        self.model.regress_forces = False
        self.model.regress_stress = False

    @torch.no_grad()
    def __call__(self, atoms):
        # Evaluate EqV3 in the cyclic y,z,x basis used at the Eden interface.
        positions = atoms.positions[:, [1, 2, 0]]
        cell = atoms.cell.array[:, [1, 2, 0]]
        states = {}

        def capture(depth):
            def hook(module, inputs, output):
                states[depth] = output.detach().transpose(1, 2).contiguous()

            return hook

        layers = [
            (2, self.model.blocks[1]),
            (4, self.model.blocks[3]),
            (7, self.model.norm),
        ]
        handles = [
            module.register_forward_hook(capture(depth)) for depth, module in layers
        ]
        try:
            outputs = []
            for sign in (1, -1):
                geometry = Atoms(
                    numbers=atoms.numbers,
                    positions=sign * positions,
                    cell=sign * cell,
                    pbc=True,
                )
                batch = self.collate(
                    [self.calc.a2g.convert(geometry)], otf_graph=True
                ).to(self.device)
                states.clear()
                self.model(batch)
                outputs.append(tuple(states[depth] for depth, _ in layers))
        finally:
            for handle in handles:
                handle.remove()
        parity = np.repeat([(-1) ** ell for ell in range(5)], [1, 3, 5, 7, 9])
        parity = torch.as_tensor(parity, dtype=torch.float32, device=self.device)
        values = tuple((x + y * parity) * 0.5 for x, y in zip(*outputs))
        if any(
            x.shape != (len(atoms), 128, 25) or not torch.isfinite(x).all()
            for x in values
        ):
            raise ValueError("EqV3 returned an invalid layer representation")
        return values
