"""Compare the Si example with archived outputs from the research implementation."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("si_reference.json").read_text())
    with np.load(args.prediction, allow_pickle=False) as data:
        field = data["deformation_density"]
        np.testing.assert_array_equal(field.shape, expected["grid_shape"])
        actual = field[tuple(np.asarray(expected["indices"]).T)]
    np.testing.assert_allclose(
        actual,
        expected["deformation_density_e_per_A3"],
        rtol=expected["rtol"],
        atol=expected["atol"],
    )
    print(f"Matched {len(actual)} archived Si probe values.")


if __name__ == "__main__":
    main()
