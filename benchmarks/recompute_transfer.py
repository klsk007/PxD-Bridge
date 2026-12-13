"""Check transfer statistics using archived scores and NumPy.

Run python benchmarks/recompute_transfer.py to verify the endpoint archive
and print the sensitivity analyses. Pass --write to regenerate the JSON.
Rows in the source CSV files define the resampling order. The strain scan
resamples ten parents in family-name order. Equal-system weighting uses
the mean for each distinct element set, in order of first appearance.
Except where marked otherwise, the paired intervals use 10,000 draws
(seed 42). The frozen 578-pair teacher comparisons and the scan against
the teacher use 20,000 (seed 922806). The additional scan comparison
against no_xminus is reported for both seeds. The original seed and
shallow-readout files contain summaries rather than individual scores.

For the scan, E0 and E1 are the reference and strained density errors,
EdNe and EdRel are the response errors relative to the parent electron
count and the DFT density change. All four are percentages. A matched
win requires beating EdenGNN-Uni at both signs for a given parent,
strain type and absolute strain. For the candidate manifest, only
in_frozen_578=1 contributes to the primary results. The late score
columns pertain only to the sensitivity analysis.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "endpoint_cancellation_578.json"
SOURCES = {"eden": "eden", "random": "v2_random", "distill": "v2"}


def table(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def column(rows, key, dtype=float):
    return np.array([r[key] for r in rows], dtype=dtype)


def interval(delta, seed=42, draws=10_000):
    """Two-sided paired percentile interval for the mean within-parent difference."""
    rng = np.random.default_rng(seed)
    n = len(delta)
    means = np.empty(draws)
    for i in range(0, draws, 500):
        idx = rng.integers(0, n, (min(500, draws - i), n))
        means[i:i + len(idx)] = delta[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def compare(a, b, **options):
    return dict(n=len(a), a_mean=a.mean(), b_mean=b.mean(),
                a_minus_b_pp=(a-b).mean(), ci95_pp=interval(a-b, **options),
                a_lower=int((a < b).sum()), reduction_pct=100 * (1 - a.mean()/b.mean()))


def cancellation(rows):
    fields = {}
    for model, prefix in SOURCES.items():
        e0, e1, ed = (column(rows, f"{prefix}_{k}_pct") for k in ("E0", "E1", "EdNe"))
        s = e0 + e1
        c = s - ed
        assert np.all(s > 0) and np.all((c >= 0) & (c <= s))
        fields[model] = dict(E0_pct=e0, E1_pct=e1, EdNe_pct=ed, S_pp=s, C_pp=c,
                             C_over_S=c/s, C_over_S_pct=100*(c/s))

    def worse(model):
        return ((fields[model]["E0_pct"] > fields["eden"]["E0_pct"]) &
                (fields[model]["E1_pct"] > fields["eden"]["E1_pct"]))

    def describe(mask):
        n = int(mask.sum())
        means = {m: {k: x[mask].mean() for k, x in metrics.items()}
                 for m, metrics in fields.items()}
        wins = {}
        for a, b in (("distill", "eden"), ("random", "eden"), ("distill", "random")):
            count = int((fields[a]["EdNe_pct"][mask] < fields[b]["EdNe_pct"][mask]).sum())
            wins[f"{a}_vs_{b}"] = dict(wins=count, win_pct=100*count/n)
        return dict(n=n, means=means, redistribution_wins=wins)

    index = worse("distill")
    common = index & worse("random")
    assert index.sum() == 126 and common.sum() == 118
    subsets = dict(all=describe(np.ones(len(rows), bool)),
                   distill_worse_both=describe(index), both_models_worse_both=describe(common))
    assert subsets["distill_worse_both"]["redistribution_wins"]["distill_vs_eden"]["wins"] == 106
    assert [v["wins"] for v in subsets["both_models_worse_both"]["redistribution_wins"].values()] == [99, 35, 104]
    differences = {}
    for other in ("eden", "random"):
        comparisons = {}
        for key in ("C_over_S_pct", "C_pp", "S_pp", "EdNe_pct"):
            diff = fields["distill"][key] - fields[other][key]
            comparisons[key] = dict(mean_pp=diff.mean(), ci95_pp=interval(diff))
        differences[f"distill_minus_{other}"] = comparisons
    pairs = []
    for i, row in enumerate(rows):
        pair = dict(material_id=row["material_id"], arm=row["arm"],
                    distill_worse_both=bool(index[i]), both_models_worse_both=bool(common[i]))
        for m, metrics in fields.items():
            pair[m] = {key: array[i] for key, array in metrics.items()}
        pairs.append(pair)
    return dict(source="periodic_table_578.csv", source_prefixes=SOURCES,
                models={"eden": "EdenGNN-Uni", "random": "Random EqV3", "distill": "PxD-Distill"},
                protocol="Post-hoc diagnostic on the locked 578 pairs, seed 922806 models.",
                definitions=dict(S_pp="E0_pct + E1_pct", C_pp="S_pp - EdNe_pct",
                                 C_over_S="C_pp / S_pp, averaged over individual pairs",
                                 C_over_S_pct="100 * C_over_S",
                                 worse_both="Strictly larger E0 and E1 than EdenGNN-Uni on the same pair",
                                 redistribution_wins="Strictly smaller EdNe_pct than comparator"),
                bootstrap=dict(method="Paired parent-level percentile bootstrap of mean differences",
                               resamples=10000, seed=42, generator="numpy.default_rng",
                               confidence_level=0.95, order="source CSV", unit="percentage points"),
                subsets=subsets, full_sample_differences=differences, pairs=pairs)


def scan(frozen):
    rows = table("strain200_bidirectional_scan.csv")
    families = column(rows, "family", str)
    strain = column(rows, "strain_percent")
    direction = column(rows, "direction", str)
    assert len(rows) == 200 and len(set(families)) == 10
    assert set(column(rows, "material_id", str)) <= frozen
    assert np.all(direction == np.where(strain < 0, "compression", "tension"))
    pairs = defaultdict(list)
    for i, row in enumerate(rows):
        pairs[row["family"], row["strain_type"], abs(strain[i])].append(i)
    assert len(pairs) == 100 and all(len(ix) == 2 and strain[ix].sum() == 0 for ix in pairs.values())

    def parent_means(values, mask):
        return np.array([values[mask & (families == f)].mean() for f in sorted(set(families))])

    errors = {}
    wins = {}
    results = {}
    for model in ("eden", "no_xminus", "distill"):
        values = errors[model] = column(rows, f"{model}_EdNe_pct")
        l1 = column(rows, f"{model}_delta_L1_e")
        np.testing.assert_allclose(values, 100*l1/column(rows, "ref_grid_electrons"))
        static = column(rows, f"{model}_E1_pct")
        stats = results[model] = {}
        for sign in ("compression", "tension"):
            mask = direction == sign
            stats[sign] = dict(E1_pct=static[mask].mean(), EdNe_pct=values[mask].mean())
            if model != "eden":
                delta = values - errors["eden"]
                p = parent_means(delta, mask)
                stats[sign].update(wins=int((delta[mask] < 0).sum()), parent_wins=int((p < 0).sum()),
                                   minus_eden_ci95_pp=interval(p, 922806, 20000))
        if model != "eden":
            wins[model] = Counter(f for (f, _, _), ix in pairs.items()
                                  if (values[ix] < errors["eden"][ix]).all())
            stats["wins_both"] = sum(wins[model].values())
    added = {f: wins["distill"][f] - wins["no_xminus"][f] for f in sorted(set(families))}
    assert (results["distill"]["wins_both"], results["no_xminus"]["wins_both"]) == (76, 59)
    assert {f: v for f, v in added.items() if v} == {"Na2O": 6, "SnAs": 6, "CaBr2": 3, "LiTaO3": 2}
    p = parent_means(errors["distill"] - errors["no_xminus"], strain != 0)
    results.update(additional_wins_both=added, distill_minus_no_xminus_pp=p.mean(),
                   ci95_pp_20000_seed42=interval(p, 42, 20000),
                   ci95_pp_20000_seed922806=interval(p, 922806, 20000))
    return results


def sensitivity(rows, candidates, bulk):
    ids = column(rows, "material_id", str)
    eden, distill, random = (column(rows, f"{prefix}_EdNe_pct") for prefix in ("eden", "v2", "v2_random"))
    arm = column(rows, "arm", str)
    stats = {}
    for group in ("all", "strain", "rattle"):
        mask = np.ones(len(rows), bool) if group == "all" else arm == group
        stats[group] = dict(distill_vs_eden_20000_seed922806=compare(distill[mask], eden[mask], seed=922806, draws=20000),
                            random_vs_eden=compare(random[mask], eden[mask]),
                            distill_vs_random=compare(distill[mask], random[mask]))
    ref = load("periodic_table_578_summary.json")["all"]["redistribution_Ne_pct"]
    np.testing.assert_allclose(stats["all"]["distill_vs_eden_20000_seed922806"]["ci95_pp"],
                               ref["v2_minus_eden_ci95"], atol=1e-12)
    stats["distill_vs_no_xminus"] = compare(distill, column(rows, "v2_noodd_EdNe_pct"))
    for cohort in ("initial500", "extra100"):
        mask = np.array([candidates[mid]["cohort"] == cohort for mid in ids])
        stats[cohort] = compare(distill[mask], eden[mask])
    assert (stats["initial500"]["n"], stats["extra100"]["n"]) == (494, 84)
    excluded = [row for row in candidates.values() if row["in_frozen_578"] == "0"]
    sizes = column(excluded, "sites")
    stats["excluded"] = dict(n=len(excluded), mean_atoms=sizes.mean(), median_atoms=np.median(sizes),
                             arms=Counter(r["arm"] for r in excluded))
    late, = [row for row in excluded if row["late_eden_EdNe_pct"]]
    assert late["material_id"] == "mp-1207478"
    stats["including_late"] = compare(np.append(distill, float(late["late_distill_EdNe_pct"])),
                                      np.append(eden, float(late["late_eden_EdNe_pct"])))
    systems = defaultdict(list)
    for i, r in enumerate(rows):
        assert r["arm"] == candidates[ids[i]]["arm"]
        systems[tuple(sorted(r["elements"].split(",")))].append(i)
    assert len(systems) == 555
    def equal_systems(values):
        return np.array([values[ix].mean() for ix in systems.values()])
    stats["equal_element_sets"] = compare(equal_systems(distill), equal_systems(eden))

    archive = {r["material_id"]: r for r in bulk}
    w35 = table("bulk_w35_scores.csv")
    w_ids = {r["material_id"] for r in w35}
    assert len(w_ids) == 35 and w_ids.isdisjoint(ids)
    assert w_ids == {k for k, r in archive.items() if r["contains_W"] == "True"}
    for kind in sorted({r["calc_type"] for r in w35}):
        part = [r for r in w35 if r["calc_type"] == kind]
        stats[kind] = dict(n=len(part), eden=column(part, "eden").mean(), distill=column(part, "v2_0_0").mean())
    history = [archive[mid] for mid in ids]
    stats["matched_static"] = {}
    for key, field in (("eden", "eden"), ("v2_0_0", "v2")):
        a, b = column(history, key), column(rows, f"{field}_E0_pct")
        stats["matched_static"][field] = dict(historical=a.mean(), recomputed=b.mean())
    change = abs(column(history, "eden") - column(rows, "eden_E0_pct"))
    top = np.argsort(-change)[:20]
    assert all("W" not in rows[i]["elements"].split(",") for i in top)
    keep = ~np.isin(ids, ids[top])
    stats["excluded_top20_ids"] = ids[top].tolist()
    stats["without_top20"] = compare(distill[keep], eden[keep])
    stats["bulk1000"] = compare(column(bulk, "v2_0_0"), column(bulk, "eden"))
    return stats


def controls():
    seeds = load("three_seed_10epoch_replication.json")
    runs = seeds["runs"]
    assert len({r["checkpoint_sha256"] for r in runs.values()}) == 6
    assert all((r["epochs"], r["stage1_epochs"], r["stage2_epochs"]) == (10, 4, 6) for r in runs.values())
    assert {k for k, v in runs.items() if "bulk1000_Erho_mean_pct" in v} == {
        "pretrained_922806", "pretrained_922807", "pretrained_922808", "random_922806"}
    verified = {}
    for arm, summary in seeds["arm_summary"].items():
        for key, record in summary.items():
            values = [runs[f"{arm}_{seed}"][key] for seed in seeds["seeds"]]
            pair = [np.mean(values), np.std(values, ddof=1)]
            np.testing.assert_allclose(pair, [record["mean"], record["sd"]], atol=1e-12)
            verified[f"{arm}_{key}"] = pair
    assert len(verified) == 13
    paired = [runs[f"random_{s}"]["periodic578_EdNe_mean_pct"] -
              runs[f"pretrained_{s}"]["periodic578_EdNe_mean_pct"] for s in seeds["seeds"]]
    paired_wins = [seeds["paired_pretrained_vs_random"][str(s)]["periodic578_pretrained_wins"]
                   for s in seeds["seeds"]]
    early = load("three_seed_pretraining_control.json")["model"]
    assert all(early[key]["epoch"] == 4 for key in runs)
    strain = table("strain100.csv")
    old = np.mean(column(strain, "eden_redistribution_pct") /
                  column(strain, "dft_change_fraction_of_reference_electrons"))
    np.testing.assert_allclose(old, early["eden"]["errors"]["redistribution"])
    shallow = load("shallow_b123_ablation.json")
    pooled = shallow["periodic578"]["all_EdNe"]
    s, d = pooled["shallow_vs_eden"], pooled["distill_vs_shallow"]
    fraction = 100 * (s["b_mean"] - s["a_mean"]) / (s["b_mean"] - d["a_mean"])
    np.testing.assert_allclose(d["b_mean"], s["a_mean"])
    np.testing.assert_allclose(d["a_mean"] - d["b_mean"], d["diff_mean_pp"])
    return dict(seed_mean_sample_sd=verified, early_eden_EdRel_pct=old, shallow_fraction_pct=fraction,
                three_seed_mean_gain_sd_pp=[np.mean(paired), np.std(paired, ddof=1)],
                archived_578_pretrained_wins_vs_random=paired_wins,
                archived_distill_vs_shallow=d,
                archived_bulk_wins=shallow["bulk1000"]["all_1000"]["distill_vs_shallow"]["a_wins"],
                shallow_minus_distill_pp={arm: -shallow["periodic578"][arm]["distill_vs_shallow"]["diff_mean_pp"]
                                          for arm in ("strain_290_EdNe", "rattle_288_EdNe")})


def probe_weights(directory):
    """Sum B5 through B7 using unrounded attention profiles from Fig. 5."""
    warm = load(directory / "attn_stats_dft1616_from_teacher.json")
    direct = load(directory / "attn_stats_dft1616_scratch.json")
    matched = load(directory / "attn_stats_pert_probe.json")
    labels = ["0e", "1o", "2e", "3o", "4e", "1e", "2o", "3e", "4o"]
    stats = {}
    for name, result in (("teacher", warm["before"]), ("equilibrium_DFT", direct["after"]),
                         ("teacher_then_DFT", warm["after"]), ("static", matched["static"]["all"]),
                         ("response", matched["redistribution"]["all"])):
        attention = np.vstack([result["nat_mean_by_ell"], result["odd_mean_by_ell"]])
        assert attention.shape == (9, 7) and result["depths"] == list(range(1, 8))
        np.testing.assert_allclose(attention.sum(axis=1), 1, atol=1e-6)
        deep = 100 * attention[:, 4:].sum(axis=1)
        stats[name] = dict(n_atoms=result["n_atoms"], B5_to_B7_pct=dict(zip(labels, deep)),
                           natural_range=[min(deep[:5]), max(deep[:5])], all_range=[min(deep), max(deep)],
                           scalar_increasing=bool(np.all(np.diff(attention[0]) > 0)))
    stats["response_minus_static_pp"] = {
        label: stats["response"]["B5_to_B7_pct"][label] - stats["static"]["B5_to_B7_pct"][label]
        for label in labels}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the endpoint archive")
    args = parser.parse_args()
    rows = table("periodic_table_578.csv")
    bulk = table("bulk1000_scores.csv")
    candidates = {r["material_id"]: r for r in table("periodic600_candidates.csv")}
    frozen = {r["material_id"] for r in rows}
    assert len(rows) == len(frozen) == 578 and len(candidates) == 600
    assert frozen == {k for k, v in candidates.items() if v["in_frozen_578"] == "1"}
    assert set(candidates) <= {r["material_id"] for r in bulk}
    assert frozen.isdisjoint(r["material_id"] for r in table("strain100.csv"))
    endpoint = cancellation(rows)
    checks = dict(scan=scan(frozen), perturbations=sensitivity(rows, candidates, bulk), controls=controls(),
                  endpoints={k: v for k, v in endpoint.items() if k != "pairs"})
    probes = HERE.parent / "analysis" / "depth_attnres"
    if probes.is_dir():
        checks["probe_weights"] = probe_weights(probes)
    if args.write:
        ARCHIVE.write_text(json.dumps(endpoint, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    stored = load(ARCHIVE.name)
    # Allow last-bit variation between NumPy builds for aggregated values.
    def rounded(obj):
        return json.loads(json.dumps(obj), parse_float=lambda v: round(float(v), 10))
    assert rounded(stored) == rounded(endpoint), "Endpoint results differ from the archive"
    print(json.dumps(checks, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
