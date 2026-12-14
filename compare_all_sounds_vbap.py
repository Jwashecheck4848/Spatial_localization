"""VBAP (Dec 12-13) vs physical ring speakers (Dec 3) over all seven sounds -- post-treatment.

compare_all_sounds_post_treatment.py for conditions_post_treatment_vbap.json. The VBAP side is
this run (sounds_ring_vbap + fphon_ring_vbap); the mono side is the Dec 3 run's results, read
only (ref_sounds_ring_mono + ref_fphon_ring_mono: disabled reference conditions whose
results_dir points at Objective_localization_rings_post_treatment_output; nothing is written
there). Statistics from compare_conditions.compare_pair on the 36 matched ring directions;
delta = VBAP - mono (positive = VBAP localizes worse). Each side carries its own mount (VBAP:
the 0 deg ring pink noise of Dec 12; mono: the 36-position fit of Dec 3). Output goes to this
registry's output_root.

    python compare_all_sounds_vbap.py
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from compare_conditions import (_fig_by_stimulus, _fig_profile, _load_registry, _profile_suffix,
                                _results_dir, compare_pair, load_condition_results, output_root)

CONDITIONS_FILE = "conditions_post_treatment_vbap.json"
GROUPS = {"inner": (["ref_sounds_ring_mono", "ref_fphon_ring_mono"],
                    ["sounds_ring_vbap", "fphon_ring_vbap"])}


def name_of(group: str) -> str:
    return f"all_sounds_{group}_mono_vs_vbap"


def _load_and_concat(registry: dict, names: list[str]) -> pd.DataFrame | None:
    """Results of the named conditions; reference_only ones are read although disabled."""
    frames = []
    for name in names:
        c = registry["conditions"].get(name)
        if c is None or not (c.get("enabled", True) or c.get("reference_only")):
            continue
        rd = _results_dir(registry, name)
        if not (rd / "all_trials.csv").exists():
            print(f"  [skip] {name}: no results in {rd}")
            continue
        frames.append(load_condition_results(rd)[0])
    return pd.concat(frames, ignore_index=True) if frames else None


def run_group(registry: dict, group: str) -> dict | None:
    mono_names, vbap_names = GROUPS[group]
    name = name_of(group)
    df_mono = _load_and_concat(registry, mono_names)
    df_vbap = _load_and_concat(registry, vbap_names)
    if df_mono is None or df_vbap is None:
        print(f"  [skip] {name}: mono or VBAP results missing")
        return None
    comp = compare_pair(df_vbap, df_mono, "vbap", "mono", match="cells")
    if "error" in comp:
        print(f"  [skip] {name}: {comp['error']}")
        return None
    root = output_root(registry)
    out_dir = root / "results" / "comparisons" / name
    fig_dir = root / "figures" / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f1 = fig_dir / f"{name}_by_stimulus.png"
    _fig_by_stimulus(comp, f1)
    f2 = fig_dir / f"{name}_{_profile_suffix(comp)}.png"
    _fig_profile(df_vbap, df_mono, comp, f2)
    comp["figures"] = [str(f1), str(f2)]
    comp["_provenance"] = {"group": group, "mono_conditions": mono_names,
                           "vbap_conditions": vbap_names,
                           "mono_results_read_from": [str(_results_dir(registry, n)) for n in mono_names]}
    out_json = out_dir / "comparison.json"
    out_json.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"[ok] {name}: sounds = {list(comp['per_stimulus'].keys())}; wrote {out_json}")
    return comp


def main(groups: list[str] | None = None, conditions_file: str = CONDITIONS_FILE) -> dict:
    registry = _load_registry(conditions_file)
    out = {}
    for g in groups or list(GROUPS):
        comp = run_group(registry, g)
        if comp is not None:
            out[g] = comp
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions-file", default=CONDITIONS_FILE)
    a = ap.parse_args()
    main(None, a.conditions_file)
