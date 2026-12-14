"""Pre-flight check for the post-treatment VBAP run (conditions_post_treatment_vbap.json).

    python check_paths_vbap.py           # ~1 min: folders, WAV headers, clip logs
    python check_paths_vbap.py --quick   # folder discovery only

Reads the registry, folder listings, WAV headers and clip-log CSVs (no audio samples); writes
nothing except a temporary probe file in the output folder, deleted again. OK / WARN / FAIL per
check; exit code 1 if anything FAILed. Sections 1-5 are check_paths_post_treatment.py's (packages;
every condition finds its sessions; every folder belongs to one condition; WAV parts and clip
logs, incl. 720 trials / 6 sounds per Sounds session, 120 per phoneme session, and the logged
elevation against the ring in the folder name; output folder). New here:

  6. The mount source: pink noise only, physical speakers (SourceType Mono), one ring of
     azimuths at one elevation -> the mount's elevation handedness is set by the upright rule.
     The VBAP conditions' sessions really are VBAP (SourceType Vbp_*).
  7. The Dec 3 mono reference results used by the VBAP-vs-mono comparisons (read only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import check_paths as cp  # noqa: E402  (ok/warn/fail, package + output checks)
import check_paths_post_treatment as cpt  # noqa: E402
from check_paths import ok, warn, fail  # noqa: E402

CONDITIONS_FILE = "conditions_post_treatment_vbap.json"


def check_mount_and_render(reg: dict) -> None:
    import numpy as np
    import run_post_treatment as rpt
    from zyldoa import calibrate, mixed_sessions

    print("\n[6] Mount source and render type")
    conds = {n: c for n, c in reg["conditions"].items() if c.get("enabled", True)}
    sources = [n for n, c in conds.items() if c.get("calibration", {}).get("mode") != "external"]
    if len(sources) != 1:
        fail(f"expected one self-calibrated mount source, found {sources or 'none'}")
    for name, c in conds.items():
        cal = c.get("calibration", {})
        if cal.get("mode") == "external" and cal.get("source") not in conds:
            fail(f"{name}: borrows its mount from {cal.get('source')!r}, which is not an enabled condition")
        root = cp._resolve(c["data_root"])
        if not root.is_dir():
            continue
        for s in rpt.discover_sessions(root, c.get("only"), c.get("exclude"),
                                       c.get("duplicates", "latest"),
                                       bool(c.get("case_sensitive", False)), verbose=False):
            try:
                log = mixed_sessions.parse_clip_log_mixed(s, verbose=False)
            except Exception as e:  # noqa: BLE001
                fail(f"{s.name}: clip log unreadable: {e}")
                continue
            st = log["source_type"]
            want_vbap = c.get("render") == "vbap"
            if want_vbap != ("vbp" in st.lower()):
                fail(f"{name}: {s.name} has SourceType {st}, but the condition is "
                     f"{'VBAP' if want_vbap else 'physical speakers'}")
            if name not in sources:
                continue
            fams = log["families"]
            az = log["truth_az"]; el = log["truth_el"]
            span = calibrate._circular_span_deg(np.unique(np.round(az, 1)))
            els = sorted({round(float(e), 1) for e in el})
            n_az = len(np.unique(np.round(az, 1)))
            line = (f"mount source {name}: {s.name.split('___')[0]}, {len(az)} trials, "
                    f"SourceType {st}, sounds {fams}, {n_az} azimuths spanning {span:.0f} deg, "
                    f"el {els}")
            problems = []
            if fams != ["pink noise"]:
                problems.append(f"expected pink noise only, found {fams}")
            if n_az < 6 or span < 270:
                problems.append("fewer than 6 azimuths or less than 270 deg covered: the tilt "
                                "would be poorly constrained")
            (warn if problems else ok)(line + ("; " + "; ".join(problems) if problems else ""))
            hand = c.get("calibration", {}).get("elevation_handedness")
            if len(els) == 1:
                if hand == "upright":
                    print("          note: one elevation -> the mount's tilt comes from the ring, "
                          "its elevation handedness from the upright rule (Zylia up = room up)")
                else:
                    fail(f"{name}: the mount source has one elevation only; set "
                         "\"elevation_handedness\": \"upright\" in its calibration, or a +20 "
                         "phantom may be scored as -20")


def check_reference(reg: dict) -> None:
    refs = {n: c for n, c in reg["conditions"].items() if c.get("reference_only")}
    print(f"\n[7] Reference results for the comparisons (read only, {len(refs)} condition(s))")
    used = {n for spec in reg.get("comparisons", []) for n in (spec["a"], spec["b"])}
    for name, c in refs.items():
        if c.get("enabled", True):
            fail(f"{name} is reference_only but enabled: running it from this registry would "
                 f"overwrite {c['results_dir']}; set \"enabled\": false")
        rd = cp._resolve(c["results_dir"])
        have = [f for f in ("all_trials.csv", "summary.json") if (rd / f).exists()]
        if len(have) == 2:
            try:
                s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
                desc = s.get("mounting_description", "")
                n = sum(1 for _ in open(rd / "all_trials.csv", encoding="utf-8")) - 1
            except Exception as e:  # noqa: BLE001
                warn(f"{name}: {rd} unreadable ({e}); its comparisons will be skipped")
                continue
            ok(f"{name:22s} {n} trials in {rd} ({desc})")
        else:
            (warn if name in used else ok)(
                f"{name}: no results in {rd}; the comparisons that use it are skipped (run the "
                "Dec 3 pipeline, branch rings-post-treatment, to create them)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions-file", default=CONDITIONS_FILE)
    ap.add_argument("--quick", action="store_true", help="skip per-session WAV/clip-log checks")
    a = ap.parse_args()
    cf = cp._resolve(a.conditions_file)
    print(f"Registry: {cf}")
    reg = json.loads(cf.read_text(encoding="utf-8"))
    roots = sorted({c["data_root"] for c in reg["conditions"].values() if c.get("enabled", True)})
    print(f"Data root(s): {', '.join(roots)}")
    print(f"Output root : {reg.get('output_root')}")
    cp.check_packages()
    cpt.check_conditions(reg, quick=a.quick)
    cp.check_output(reg)
    check_mount_and_render(reg)
    check_reference(reg)
    print("\n" + "=" * 74)
    if cp.WARNS:
        print(f"{len(cp.WARNS)} warning(s) (the pipeline can still run; check they are expected):")
        for w in cp.WARNS:
            print(f"  - {w}")
    if cp.FAILS:
        print(f"{len(cp.FAILS)} problem(s) to fix before running the pipeline:")
        for f in cp.FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed" + (" (see warnings above)" if cp.WARNS else "")
          + ". The pipeline will read and write the folders listed at the top.")


if __name__ == "__main__":
    main()
