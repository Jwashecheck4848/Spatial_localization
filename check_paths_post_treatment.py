"""Pre-flight check for the post-treatment rings data (conditions_post_treatment.json).

    python check_paths_post_treatment.py           # ~1 min: folders, WAV headers, clip logs
    python check_paths_post_treatment.py --quick   # folder discovery only

Reads conditions_post_treatment.json, folder listings, WAV headers and clip-log CSVs (no audio
samples); writes nothing except a temporary probe file in the output folder, deleted again.
OK / WARN / FAIL per check; exit code 1 if anything FAILed. Same checks as check_paths.py
(packages, output folder: reused from it), adapted to this recording:

  2. Every enabled condition finds its sessions. Optional conditions (VBAP / outer, not recorded
     when this branch was written) are listed as "not recorded yet" instead of failing.
  3. Every session folder is claimed by exactly one condition (folder filters ignore case).
  4. Per session: every WAV part (Take_X.wav, Take_X_1.wav, ...) is 19 ch / 48 kHz / 24 bit and
     as long as its header says, and together they cover the clip log's schedule; the clip log
     parses, with the sounds and trial counts expected (Sounds_*: 6 sounds x 120 = 720 trials;
     phonemes: 120); the logged elevation matches the ring in the folder name, or a
     truth_override in conditions_post_treatment.json corrects it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import check_paths as cp  # noqa: E402  (ok/warn/fail, package + output checks)
from check_paths import ok, warn, fail  # noqa: E402

CONDITIONS_FILE = "conditions_post_treatment.json"
RING_EL = {"minus20": -20.0, "plus20": 20.0, "0": 0.0}
EXPECTED = {"sounds": (720, 6), "phonemes": (120, 1)}     # (trials, sounds) per session kind


def ring_of(folder_name: str):
    """Ring elevation named in the folder ('..._minus20_...', '..._0_...', '..._plus20_...')."""
    n = folder_name.lower()
    for tok, el in RING_EL.items():
        if re.search(rf"_{tok}_", n):
            return el
    return None


def check_conditions(reg: dict, quick: bool) -> None:
    import run_post_treatment as rpt
    from zyldoa import mixed_sessions, unity, wavio

    conds = {n: c for n, c in reg["conditions"].items() if c.get("enabled", True)}
    print(f"\n[2] Data folders and session discovery ({len(conds)} enabled conditions)")
    claimed: dict[Path, list[str]] = defaultdict(list)
    roots: set[Path] = set()
    for name, c in conds.items():
        root = cp._resolve(c["data_root"])
        roots.add(root)
        if not root.is_dir():
            fail(f"{name}: data_root does not exist: {root}")
            continue
        sessions = rpt.discover_sessions(root, c.get("only"), c.get("exclude"),
                                         c.get("duplicates", "latest"),
                                         bool(c.get("case_sensitive", False)), verbose=False)
        if not sessions:
            if c.get("optional"):
                print(f"  --    {name:20s}  not recorded yet (optional; skipped by the pipeline)")
            else:
                fail(f"{name}: no sessions under {root} match only={c.get('only')} "
                     f"exclude={c.get('exclude')}")
            continue
        ok(f"{name:20s} {len(sessions):2d} session(s): "
           + ", ".join(s.name.split('___')[0] for s in sessions))
        for s in sessions:
            claimed[s.resolve()].append(name)

    print("\n[3] Every session folder belongs to exactly one condition")
    n_total = 0
    for root in sorted(roots):
        if not root.is_dir():
            continue
        folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        n_total += len(folders)
        print(f"  {len(folders)} session folder(s) in {root}")
        for f in folders:
            owners = claimed.get(f.resolve(), [])
            if not owners:
                warn(f"{f.name}: not analysed by any condition (no WAV/CSV, or matches no "
                     "filter -- a new kind of session? add a condition for it)")
            elif len(owners) > 1:
                fail(f"{f.name}: claimed by {len(owners)} conditions: {', '.join(owners)}")
    n_claimed = sum(1 for v in claimed.values() if len(v) == 1)
    (ok if n_claimed == n_total else warn)(
        f"{n_claimed} of {n_total} session folders assigned to exactly one condition")

    if quick:
        print("\n[4] Per-session WAV / clip-log checks skipped (--quick)")
        return
    print("\n[4] Zylia WAV parts and clip logs")
    owner_of = {p: v[0] for p, v in claimed.items() if v}
    for folder in sorted(claimed, key=lambda p: p.name.lower()):
        cond = conds[owner_of[folder]]
        problems, notes, info = [], [], []
        dur = float("nan")
        try:
            wavs = wavio.list_wavs(folder)
            with wavio.open_recording(folder) as rec:
                dur = rec.n_frames / rec.sample_rate
                if rec.n_channels != cp.EXPECTED_CHANNELS:
                    problems.append(f"{rec.n_channels} channels (expected {cp.EXPECTED_CHANNELS})")
                if rec.sample_rate != cp.EXPECTED_RATE:
                    notes.append(f"{rec.sample_rate} Hz (expected {cp.EXPECTED_RATE})")
                if rec.bits_per_sample != 24:
                    problems.append(f"{rec.bits_per_sample}-bit WAV (the reader expects 24-bit)")
            for w in wavs:
                with wavio.ZyliaWav(w) as zw:
                    have, need = w.stat().st_size, zw.data_offset + zw.data_bytes
                    if have < need:
                        notes.append(f"{w.name} is {have:,} bytes but its header says {need:,}: "
                                     "truncated copy? re-copy it if possible")
            if len(wavs) > 1:
                info.append(f"{len(wavs)} WAV parts read as one ("
                            + " + ".join(w.name for w in wavs) + ")")
        except Exception as e:  # noqa: BLE001
            problems.append(f"WAV unreadable: {e}")
        n_trials, fam_s, els = None, "", []
        try:
            log = mixed_sessions.parse_clip_log_mixed(folder, verbose=False)
            n_trials = len(log["trial"])
            counts = {f: int((log["stim_index"] == unity.FAMILY_STIM_INDEX[f]).sum())
                      for f in log["families"]}
            fam_s = ", ".join(f"{f} {n}" for f, n in counts.items())
            kind = "sounds" if "sounds_" in folder.name.lower() else (
                "phonemes" if "phonemes" in folder.name.lower() else None)
            if kind:
                want_n, want_f = EXPECTED[kind]
                if n_trials != want_n or len(counts) != want_f:
                    notes.append(f"clip log has {n_trials} trials / {len(counts)} sound(s) "
                                 f"({fam_s}); a {kind} session should have {want_n} / {want_f}")
            span = float(log["onset_unity_s"][-1] - log["onset_unity_s"][0])
            if dur == dur and dur < span:
                notes.append(f"recording ({dur / 60:.1f} min) is shorter than the clip log's "
                             f"schedule ({span / 60:.1f} min): trials past the end are dropped")
            stem = log["csv_name"].rsplit("___", 1)[0]
            if stem.lower() != folder.name.lower():
                info.append(f"CSV is named {log['csv_name']} (sounds are read per trial from "
                            "ClipName, so this does not matter)")
            els = sorted({round(float(e), 1) for e in log["truth_el"]})
            ring = ring_of(folder.name)
            if ring is not None and els != [ring]:
                ov = rpt.override_for(folder.name, cond.get("truth_overrides"))
                fixed = (ov is not None and float(ov["elevation_deg"]) == ring and
                         (ov.get("if_logged_elevation_deg") is None
                          or els == [float(ov["if_logged_elevation_deg"])]))
                msg = (f"clip log says el {els} deg but the folder is the {ring:+g} deg ring")
                if fixed:
                    info.append(msg + f" -> corrected by the truth override (scored at "
                                f"el {ring:+g} deg)")
                else:
                    notes.append(msg + "; if the speakers really were on that ring, add a "
                                 "truth_override for it in conditions_post_treatment.json")
        except Exception as e:  # noqa: BLE001
            problems.append(f"clip log unreadable: {e}")
        line = (f"{folder.name[:56]:56s} {dur / 60:5.1f} min, {n_trials} trials, "
                f"logged el {els}")
        if problems:
            fail(f"{line}: " + "; ".join(problems + notes))
        elif notes:
            warn(f"{line}: " + "; ".join(notes))
        else:
            ok(line)
        if fam_s:
            print(f"          sounds: {fam_s}")
        for i in info:
            print(f"          note: {i}")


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
    check_conditions(reg, quick=a.quick)
    cp.check_output(reg)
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
