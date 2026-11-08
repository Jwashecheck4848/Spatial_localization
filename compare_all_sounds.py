"""Mono vs VBAP by sound type, for the inner rings and for the outer speakers separately.

Rings branch (Objective_localization_rings). Each sound batch lives in its own condition
(pn_*, fphon_*, newstim_*), so this script concatenates their per-trial results into one "mono"
and one "vbap" table per group and reuses compare_conditions.py's matched-cell statistics:

  inner  = the three rings (el -20, 0, +20) pooled: *_ring_mono vs *_ring_vbap, on matched
           directions (the VBAP phantoms sit at the ring positions)
  outer  = the 24 outer speakers (*_outer_mono) vs the VBAP180 phantoms (*_outer_vbap). The
           phantoms were rotated 180 deg in azimuth in Unity so that VBAP does not simply play
           the speaker at the target, so no direction is shared: each side is pooled over all
           of its own directions (same elevations, different azimuths).

The two groups are never pooled. Each comparison covers every sound (pink noise, phonemes,
250/1000/4000 Hz tones, phone ringing, applause), broken down per sound.

Prereq: run_analysis.py has produced results for the conditions below.

Run:  python compare_all_sounds.py               (both groups)
      python compare_all_sounds.py --group outer
Writes <output_root>/results/comparisons/all_sounds_<group>_mono_vs_vbap/comparison.json and
<output_root>/figures/comparisons/all_sounds_<group>_mono_vs_vbap_*.png
(output_root comes from conditions.json).
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from compare_conditions import (
    _load_registry, _results_dir, load_condition_results, output_root,
    compare_pair, _fig_by_stimulus, _fig_profile, _profile_suffix,
)

GROUPS = {
    "inner": (["pn_ring_mono", "fphon_ring_mono", "newstim_ring_mono"],
              ["pn_ring_vbap", "fphon_ring_vbap", "newstim_ring_vbap"]),
    "outer": (["pn_outer_mono", "fphon_outer_mono", "newstim_outer_mono"],
              ["pn_outer_vbap", "fphon_outer_vbap", "newstim_outer_vbap"]),
}
MATCH = {"inner": "cells", "outer": "pooled"}


def name_of(group: str) -> str:
    return f"all_sounds_{group}_mono_vs_vbap"


def _load_and_concat(registry: dict, names: list[str]) -> pd.DataFrame | None:
    frames = []
    for name in names:
        if name not in registry["conditions"] or not registry["conditions"][name].get("enabled", True):
            print(f"  [skip] {name}: not an enabled condition in conditions.json")
            continue
        rd = _results_dir(registry, name)
        if not (rd / "all_trials.csv").exists():
            print(f"  [skip] {name}: no results yet (run `python run_analysis.py "
                  f"--condition {name}` first)")
            continue
        df, _ = load_condition_results(rd)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def run_group(registry: dict, group: str) -> dict | None:
    mono_names, vbap_names = GROUPS[group]
    name = name_of(group)
    df_mono = _load_and_concat(registry, mono_names)
    df_vbap = _load_and_concat(registry, vbap_names)
    if df_mono is None or df_vbap is None:
        print(f"  [skip] {name}: mono or VBAP results missing")
        return None
    # a = VBAP, b = mono, so delta = VBAP - mono (positive = VBAP localizes worse), the same
    # orientation as the registry comparisons. (On newdata-fix this call had mono first, so its
    # all-sounds delta was mono - VBAP although the notebook text said VBAP - mono.)
    comp = compare_pair(df_vbap, df_mono, "vbap", "mono", match=MATCH[group])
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
                           "vbap_conditions": vbap_names}
    out_json = out_dir / "comparison.json"
    out_json.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    how = ("pooled, directions not matched" if comp.get("matching") == "pooled"
           else f"{comp['n_shared_cells']} matched directions")
    print(f"[ok] {name}: {how}; sounds = {list(comp['per_stimulus'].keys())}")
    print(f"wrote {out_json}")
    return comp


def main(groups: list[str] | None = None, conditions_file: str = "conditions.json") -> dict:
    registry = _load_registry(conditions_file)
    out = {}
    for g in groups or list(GROUPS):
        comp = run_group(registry, g)
        if comp is not None:
            out[g] = comp
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=sorted(GROUPS), default=None, help="one group only")
    ap.add_argument("--conditions-file", default="conditions.json")
    a = ap.parse_args()
    main([a.group] if a.group else None, a.conditions_file)
