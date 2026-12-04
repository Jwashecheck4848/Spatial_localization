"""Mono vs VBAP over all seven sounds, inner rings and outer speakers separately (post-treatment).

compare_all_sounds.py for conditions_post_treatment.json: the six 200 ms sounds live in
`sounds_*` and the phonemes in `fphon_*`, so each side concatenates those two conditions and the
statistics come from compare_conditions.compare_pair (matched directions for the rings, pooled
for the outer speakers). delta = VBAP - mono (positive = VBAP localizes worse). A group whose
mono or VBAP conditions have no results yet (VBAP not recorded) is skipped with a note.

    python compare_all_sounds_post_treatment.py            # both groups
    python compare_all_sounds_post_treatment.py --group inner
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from compare_conditions import (_fig_by_stimulus, _fig_profile, _load_registry, _profile_suffix,
                                _results_dir, compare_pair, load_condition_results, output_root)

CONDITIONS_FILE = "conditions_post_treatment.json"
GROUPS = {
    "inner": (["sounds_ring_mono", "fphon_ring_mono"], ["sounds_ring_vbap", "fphon_ring_vbap"]),
    "outer": (["sounds_outer_mono", "fphon_outer_mono"], ["sounds_outer_vbap", "fphon_outer_vbap"]),
}
MATCH = {"inner": "cells", "outer": "pooled"}


def name_of(group: str) -> str:
    return f"all_sounds_{group}_mono_vs_vbap"


def _load_and_concat(registry: dict, names: list[str]) -> pd.DataFrame | None:
    frames = []
    for name in names:
        c = registry["conditions"].get(name)
        if c is None or not c.get("enabled", True):
            continue
        rd = _results_dir(registry, name)
        if not (rd / "all_trials.csv").exists():
            print(f"  [skip] {name}: no results yet")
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
    comp["_provenance"] = {"group": group, "mono_conditions": mono_names, "vbap_conditions": vbap_names}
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
    ap.add_argument("--group", choices=sorted(GROUPS), default=None)
    ap.add_argument("--conditions-file", default=CONDITIONS_FILE)
    a = ap.parse_args()
    main([a.group] if a.group else None, a.conditions_file)
