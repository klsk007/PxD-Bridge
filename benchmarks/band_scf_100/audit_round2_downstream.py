"""Recompute downstream statistics from the archived CSV and JSON files.

Run with Python and NumPy. Use --n17-chgcar PATH for the optional density
threshold diagnostic on the original gzipped DFT CHGCAR (not redistributed).
The path manifest retains only the material ID, reference path and point count.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = ("edengnn", "pxd_v200", "pxd_dft1616")


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def table(name, n):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    by_id = {row["material_id"]: row for row in records}
    assert len(records) == len(by_id) == n
    return by_id


def contrast(values, draws):
    assert values.shape == (draws.shape[1],)
    bounds = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": bounds.tolist()}


def stats(values):
    assert np.isfinite(values).all()
    return {
        "n": len(values),
        "mean": values.mean(axis=0).tolist(),
        "median": np.median(values, axis=0).tolist(),
        "uni_wins_vs_eden": int((values[:, 2] < values[:, 0]).sum()),
    }


def bulk():
    data = read_json("band_bundle.json")
    manifest = {r["material_id"]: r for r in read_json("manifest100.json")}
    ids = sorted(data["ref"])
    assert len(ids) == 100 and set(ids) == data["pert"].keys() == manifest.keys()
    pool = table("../periodic_table_578.csv", 578)
    assert ids == sorted(
        np.random.default_rng(20261204).choice(list(pool), 100, replace=False)
    )
    assert all(r["nk_band"] == 100 for r in manifest.values())
    assert len({e for i in ids for e in pool[i]["elements"].split(",")}) == 68
    ref = [data["ref"][i] for i in ids]
    pert = [data["pert"][i] for i in ids]
    arms = np.array([r["arm"] for r in pert])
    assert (arms == "strain").sum() == 57 and (arms == "rattle").sum() == 43

    def extract(rows, fmt):
        return np.array([[r[fmt.format(m)] for m in MODELS] for r in rows])

    # Cross-check both CSV tables against the JSON after harmonizing units.
    for rows, filename, suffix, units in [
        (ref, "unperturbed_100.csv", "_aug", "eV"),
        (pert, "perturbed_100.csv", "", "meV"),
    ]:
        records = table(filename, 100)
        assert records.keys() == set(ids)
        for r in rows:
            row = records[r["mid"]]
            assert r["dft_conv"] and r["dft_steps"] == int(row["dft_steps"])
            assert r["gap_dft"] == float(row["gap_dft_eV"])
            assert r["dft_time"] == float(row["dft_time_s" if suffix else "dft_time"])
            for m in MODELS:
                assert r[f"conv_{m}_aug"]
                for field in ("steps", "time"):
                    assert r[f"{field}_{m}_aug"] == float(row[f"{field}_{m}{suffix}"])
                for key, column in [
                    ("mae", "mae_band"),
                    ("aln", "mae_aligned"),
                    ("gap_err", "gap_err"),
                ]:
                    scale = 1000 if units == "eV" else 1
                    np.testing.assert_allclose(
                        r[f"{key}_{m}"] * 1000,
                        float(row[f"{column}_{units}_{m}"]) * scale,
                        rtol=1e-10,
                        atol=1e-10,
                    )

    def gaps(rows):
        return np.column_stack(
            ([r["gap_dft"] for r in rows], extract(rows, "gap_ml_{}"))
        )

    g0, gu = gaps(ref), gaps(pert)
    odd = np.array([int(float(pool[i]["nelect"])) % 2 == 1 for i in ids])
    assert odd.sum() == 17 and not g0[odd].any() and not gu[odd].any()
    both = (g0[:, 0] > 0.05) & (gu[:, 0] > 0.05)
    either = (g0[:, 0] > 0.05) | (gu[:, 0] > 0.05)
    assert both.sum() == 43 and either.sum() == 47
    change = gu - g0
    abs_err = 1000 * np.abs(change[:, 1:] - change[:, :1])
    path0 = np.array([r.get("kpath", "") for r in ref])
    pathu = np.array([r.get("kpath", "") for r in pert])
    full_path0 = np.array([manifest[i]["kpath"] for i in ids])
    assert np.all((path0 == "") | (path0 == full_path0))
    named = both & (path0 != "") & (pathu != "")
    same = named & (path0 == pathu)
    restored = both & (full_path0 == pathu) & (pathu != "")
    assert named.sum() == 40 and same.sum() == 31
    assert np.array(ids)[restored & ~same].tolist() == ["mp-779975"]

    # Reuse the same crystal draws for all contrasts with the same sample.
    rng = np.random.default_rng(42)
    all_draws = rng.integers(100, size=(10_000, 100))
    gap_draws = rng.integers(43, size=(10_000, 43))
    report = {
        "model_order": list(MODELS),
        "bootstrap": {
            "seed": 42,
            "n": 10000,
            "generator": "numpy.default_rng",
            "order": "Lexicographic material_id. Sample all 100 first, then the 43 paired nonmetals.",
            "method": "Paired percentile, 2.5 and 97.5 percentiles of the mean per-crystal differences.",
        },
    }
    for key, rows, gap in [("unperturbed", ref, g0), ("perturbed", pert, gu)]:
        band = 1000 * extract(rows, "mae_{}")
        steps = extract(rows, "steps_{}_aug")
        times = extract(rows, "time_{}_aug")
        steps_dft = np.array([r["dft_steps"] for r in rows])
        times_dft = np.array([r["dft_time"] for r in rows])
        nonmetal = gap[:, 0] > 0.05
        report[key] = {
            "density_pct": stats(extract(rows, "erho_{}")),
            "band_meV": stats(band),
            "aligned_band_meV": stats(1000 * extract(rows, "aln_{}")),
            "band_below_100_meV": (band < 100).sum(axis=0).tolist(),
            "gap_meV": stats(1000 * np.abs(gap[nonmetal, 1:] - gap[nonmetal, :1])),
            "band_uni_minus_eden_meV": contrast(band[:, 2] - band[:, 0], all_draws),
            "band_distill_minus_eden_meV": contrast(band[:, 1] - band[:, 0], all_draws),
            "steps_uni_minus_eden": contrast(steps[:, 2] - steps[:, 0], all_draws),
            "steps_dft": float(steps_dft.mean()),
            "steps_aug": steps.mean(axis=0).tolist(),
            "fewer_steps_than_dft": (steps < steps_dft[:, None]).sum(axis=0).tolist(),
            "shorter_elapsed_time_than_dft": (times < times_dft[:, None])
            .sum(axis=0)
            .tolist(),
        }
        if key == "unperturbed":
            bare = extract(rows, "steps_{}_noaug")
            assert (bare == bare[:, :1]).all()
            report[key]["mean_noaug_steps_identical_across_models"] = float(bare.mean())
        else:
            for arm in ("strain", "rattle"):
                mask = arms == arm
                report[key][arm] = {
                    "band_meV": stats(band[mask]),
                    "steps_dft": float(steps_dft[mask].mean()),
                    "steps_aug": steps[mask].mean(axis=0).tolist(),
                    "fewer_steps_than_dft": (steps[mask] < steps_dft[mask, None])
                    .sum(axis=0)
                    .tolist(),
                }
    report["gap_shift_meV"] = {
        "uni_minus_eden": contrast((abs_err[:, 2] - abs_err[:, 0])[both], gap_draws),
        "distill_minus_eden": contrast(
            (abs_err[:, 1] - abs_err[:, 0])[both], gap_draws
        ),
        "both_nonmetal": stats(abs_err[both]),
        "either_nonmetal": stats(abs_err[either]),
        "same_named_path_in_bundle": stats(abs_err[same]),
        "same_named_path_with_manifest": stats(abs_err[restored]),
        "incomplete_bundle_labels": np.array(ids)[both & ~named].tolist(),
        "pearson_both": np.corrcoef(change[both].T)[0, 1:].tolist(),
        "pearson_either": np.corrcoef(change[either].T)[0, 1:].tolist(),
    }
    report["gap_examples_eV_dft_then_models"] = {
        mid: {
            "reference": g0[ids.index(mid)].tolist(),
            "perturbed": gu[ids.index(mid)].tolist(),
            "change": change[ids.index(mid)].tolist(),
        }
        for mid in ("mp-770118", "mp-1186921")
    }
    universal = table("../dft1616/periodic578_per_pair.csv", 578)
    static = table("../dft1616/bulk1000_scores.csv", 1000)
    assert universal.keys() == pool.keys()
    redist = np.array(
        [
            [
                float(pool[i]["eden_EdNe_pct"]),
                float(pool[i]["v2_EdNe_pct"]),
                float(universal[i]["dft1616_EdNe_pct"]),
            ]
            for i in pool
        ]
    )
    density = np.array(
        [
            [float(r[k]) for k in ("v2_random", "eden", "v2_0_0", "dft1616")]
            for r in static.values()
        ]
    )
    report["ecdf_counts_above_display"] = {
        "fig6a_1.12pct": (redist > 1.12).sum(axis=0).tolist(),
        "ed2b_2.8pct_random_then_models": (density > 2.8).sum(axis=0).tolist(),
        "ed2c_260meV": (band > 260).sum(axis=0).tolist(),
    }
    return report


def tubes():
    data = read_json("tube_n17_band.json")
    settings = read_json("tube_input_settings.json")
    assert settings["scf"]["ICHARG"] == 1 and settings["band"]["ICHARG"] == 11
    assert settings["band"]["ISYM"] == 0
    for tube, expected in (
        ("n17", ("Normal", "6", "0")),
        ("n28", ("Accurate", "4", "2")),
    ):
        row = settings["inputs"][tube]
        assert (row["PREC"], row["LMAXMIX"], row["ISYM_SCF"]) == expected
    ref = np.asarray(data["dft"])
    assert ref.shape == (
        settings["band"]["points"],
        int(settings["inputs"]["n17"]["NBANDS"]),
    )
    np.testing.assert_allclose(data["kz"], np.linspace(0, 0.5, ref.shape[0]))
    n = int(data["nelect"]) // 2
    mask = ref >= data["efermi_dft"] - 4

    def gap(bands):
        return float(max(0, bands[:, n].min() - bands[:, n - 1].max()))

    result = {"n17_states_in_window": int(mask.sum()), "n17_dft_gap_eV": gap(ref)}
    for name in MODELS:
        eig = np.asarray(data[name])
        diff = 1000 * (eig - ref)[mask]
        result[name] = {
            "raw_meV": float(abs(diff).mean()),
            "offset_meV": float(diff.mean()),
            "aligned_meV": float(abs(diff - diff.mean()).mean()),
            "gap_error_meV": 1000 * abs(gap(eig) - gap(ref)),
        }
    summary = read_json("tube_n28_summary.json")
    assert summary["dft"]["steps"] == 32
    for row in summary["models"]:
        np.testing.assert_allclose(
            abs(row["gap_eV"] - summary["dft"]["gap_eV"]) * 1000, row["gap_err_meV"]
        )
    result["n28_source"] = (
        "Summary only. See tube_n28_summary.json for the reported values."
    )
    result["scf_scope"] = (
        "The tube SCF driver reads a CHGCAR with ICHARG=1, including in DFT mode. "
        "There is no archived n17 SCF log. The n28 summary records 32 DFT steps "
        "without specifying initialization. Only bulk comparisons use a verified ICHARG=2 baseline."
    )
    return result


def n17_density(path):
    """Read the n17 VASP density block, excluding one-centre occupancies."""
    with gzip.open(path, "rb") as stream:
        stream.readline()
        scale = float(stream.readline())
        cell = np.array([stream.readline().split() for _ in range(3)], float) * scale
        stream.readline()
        count = sum(map(int, stream.readline().split()))
        assert count == 102 and stream.readline().lower().startswith(b"direct")
        for _ in range(count):
            stream.readline()
        assert not stream.readline().strip()
        shape = tuple(map(int, stream.readline().split()))
        assert shape == (504, 504, 32)
        field = np.fromstring(
            stream.read().split(b"augmentation occupancies", 1)[0], sep=" "
        )
    assert field.size == np.prod(shape)
    np.testing.assert_allclose(field.mean(), 816, atol=1e-4, rtol=0)
    rho = field / abs(np.linalg.det(cell))
    return {
        "voxels": field.size,
        "electrons": float(field.mean()),
        "percent_below_e_per_A3": {
            str(t): float(100 * (rho < t).mean()) for t in (1e-3, 1e-2, 1e-1)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n17-chgcar", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = bulk()
    result["tube_diagnostics"] = tubes()
    if args.n17_chgcar:
        result["optional_n17_density"] = n17_density(args.n17_chgcar)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8", newline="\n")
    else:
        print(rendered)
