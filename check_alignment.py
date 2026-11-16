"""Trial-alignment checks for the clip-log recordings (2026-09/10 setups, 2026-11 rings).

1) After a run -- print the alignment QC + label-shift audit of every enabled condition:

       python check_alignment.py

   Healthy session: n_on_sound close to n_trials (rings: 120 per ring session, 240 per outer
   session; phonemes the same), ambiguous False, audit_suspect
   False, not EXCLUDED. Sessions whose alignment stays ambiguous after the DOA check are
   EXCLUDED from statistics: open their *_onsets.png, then either list them under
   "accept_alignment" or give "alignment_shift_override": {"<folder substring>": k} for that
   condition in conditions.json (k = the audit's best_shift: audio at trial i is trial i+k).

2) Audit an OLD output folder (first/second pass) without touching any WAV: re-align each
   cached envelope (*_align.npz) against its clip log (energy only -- the DOA check needs the
   WAVs) and report by how many whole trials the old pipeline's onsets were shifted
   (0 = correct, 10 = every position mislabelled):

       python check_alignment.py --audit-old "Z:\\...\\newdata_second_pass_output\\results"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import run_analysis as ra
from zyldoa import onsets, unity

EXP_DIR = Path(__file__).resolve().parent


def report_current(conditions_file: str = "conditions.json") -> None:
    reg = json.loads((EXP_DIR / conditions_file).read_text(encoding="utf-8"))
    print(f"{'condition':22s} {'session':58s} {'on_sound':>9s} {'ambig':>5s} {'doa_fix':>7s} {'audit':>6s}")
    for name, c in reg["conditions"].items():
        if not c.get("enabled", True):
            continue
        rd = Path(c["results_dir"])
        summ = (rd if rd.is_absolute() else EXP_DIR / rd) / "summary.json"
        if not summ.exists():
            print(f"{name:22s} (not run yet)")
            continue
        s = json.loads(summ.read_text(encoding="utf-8"))
        audit = s.get("label_shift_audit", {})
        excluded = set(s.get("alignment_excluded_sessions", []))
        for sess, q in (s.get("alignment_qc") or {}).items():
            a = audit.get(sess, {})
            flag = ("  <-- EXCLUDED (ambiguous)" if sess in excluded else
                    "  <-- CHECK" if (q.get("ambiguous") or a.get("suspect")
                                      or q.get("n_on_sound", 0) < 0.9 * q.get("n_trials", 1)) else "")
            fix = q.get("resolved_by_doa_shift")
            fix_s = "" if fix is None else f"{fix:+d}"
            print(f"{name:22s} {sess[:58]:58s} {q.get('n_on_sound'):>4}/{q.get('n_trials'):<4} "
                  f"{str(q.get('ambiguous'))[0]:>5s} {fix_s:>7s} "
                  f"{str(a.get('suspect'))[0]:>6s}{flag}")
        for sess, t in (s.get("truth_check") or {}).items():
            print(f"{'':22s} truth check {sess[:46]:46s} {t['median_miss_by_truth']} -> {t['verdict']}")
            for pf in t.get("positions_flagged", []):
                print(f"{'':24s} position {pf['position']}: fits '{pf['best']}' better {pf['miss_by_truth']}")
        mc = s.get("mount_consistency_check") or {}
        if mc.get("angle_between_mounts_deg") is not None:
            print(f"{'':22s} mount check: own-data mount differs from the applied one by "
                  f"{mc['angle_between_mounts_deg']} deg ({mc['n_positions']} positions)")


def audit_old(results_root: Path, data_root: Path) -> None:
    slug = lambda n: re.sub(r"[^A-Za-z0-9]+", "_", n).strip("_")
    folders = {slug(p.name): p for p in data_root.iterdir() if p.is_dir()}
    seen = set()
    print(f"{'session':58s} {'on_sound':>9s} {'ambig':>5s}  old pipeline shift (trials: count)")
    for npz_path in sorted(results_root.rglob("*_align.npz")):
        tag = npz_path.name[:-len("_align.npz")]
        if tag in seen or tag not in folders:
            continue
        seen.add(tag)
        z = np.load(npz_path)
        log = unity.parse_clip_log(folders[tag])
        res = onsets.align_schedule_env(z["env"], float(z["env_rate"]), log["onset_unity_s"],
                                        blocks=log["block"], clip_dur_s=log["clip_dur_s"])
        q = res["qc"]
        shift = np.round((z["onset_s"] - res["onset_s"]) / q["iti_s"]).astype(int)
        vals, cnt = np.unique(shift, return_counts=True)
        note = "" if q["n_on_sound"] >= 0.9 * q["n_trials"] else "   (weak cached envelope: re-run to verify)"
        print(f"{tag[:58]:58s} {q['n_on_sound']:>4}/{q['n_trials']:<4} {str(q['ambiguous'])[0]:>5s}  "
              f"{dict(zip(vals.tolist(), cnt.tolist()))}{note}")


def _registry_data_root(conditions_file: str = "conditions.json") -> str:
    """data_root of the first enabled condition (all rings conditions share one data folder),
    so the data location is set in one place: conditions.json."""
    reg = json.loads((EXP_DIR / conditions_file).read_text(encoding="utf-8"))
    for c in reg["conditions"].values():
        if c.get("enabled", True):
            return c["data_root"]
    raise SystemExit(f"No enabled condition in {conditions_file}; pass --data-root")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-old", default=None, help="results folder of an old (first/second pass) run")
    ap.add_argument("--data-root", default=None,
                    help="session folders (default: the data_root of the first enabled condition "
                         "in conditions.json, i.e. D:\\Audio_Localization_Jordan\\Objective_localization_rings)")
    ap.add_argument("--conditions-file", default="conditions.json")
    a = ap.parse_args()
    if a.audit_old:
        data_root = a.data_root or _registry_data_root(a.conditions_file)
        audit_old(Path(a.audit_old), Path(data_root))
    else:
        report_current(a.conditions_file)


if __name__ == "__main__":
    main()
