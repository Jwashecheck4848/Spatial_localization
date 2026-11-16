"""Pre-flight check: is the pipeline pointed at the right data and output folders?

Run this before the (hours-long) first pass, and again any time the data moves:

    python check_paths.py            # seconds: folders, WAV headers, clip logs, output folder
    python check_paths.py --quick    # skip the per-session WAV/CSV checks (folder discovery only)

It reads only conditions.json, folder listings, the WAV headers and the clip-log CSVs (no audio
samples), and writes nothing except one temporary test file in the output folder, which it
deletes again. Every check prints OK / WARN / FAIL; the exit code is 1 if anything FAILed.

What it checks:
  1. Python packages import (and their versions vs requirements.txt).
  2. Every enabled condition's data_root exists, and run_analysis.discover_sessions finds the
     sessions the condition expects (the same discovery the real run uses).
  3. Every session folder under the data root is claimed by exactly one condition (a folder
     claimed by none would silently drop out of the analysis; by two would be double-counted).
  4. Each session's Zylia WAV header: 19 channels (FAIL otherwise), 48 kHz, and the file is as
     long as its header says (shorter = a truncated copy: re-copy it from the backup if you can;
     the pipeline would drop the trials past the cut). Each clip log parses (FAIL otherwise), with
     120 trials (rings) or 240 (outer); other rates / counts / truncation are WARNings.
  5. The output folder can be created and written to, is not inside the data folder, and how much
     free space its drive has.

If the data ever moves again: change the paths in conditions.json (one find/replace of the old
prefix, e.g. in VS Code Ctrl+Shift+H) and re-run this script.
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import uuid
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

EXPECTED_CHANNELS = 19
EXPECTED_RATE = 48000
FAILS: list[str] = []
WARNS: list[str] = []


def ok(msg: str) -> None:
    print(f"  OK    {msg}")


def warn(msg: str) -> None:
    WARNS.append(msg)
    print(f"  WARN  {msg}")


def fail(msg: str) -> None:
    FAILS.append(msg)
    print(f"  FAIL  {msg}")


def _resolve(p: str) -> Path:
    """Same rule as run_analysis.load_condition: absolute as given, else relative to this folder."""
    q = Path(p)
    return q if q.is_absolute() else EXP_DIR / q


def _as_list(x) -> list[str]:
    return [x] if isinstance(x, str) else list(x or [])


def check_packages() -> None:
    print("\n[1] Python packages")
    print(f"  Python {sys.version.split()[0]} at {sys.executable}")
    pins = {}
    req = EXP_DIR / "requirements.txt"
    if req.exists():
        for line in req.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "==" in line:
                name, ver = line.split("==", 1)
                pins[name.strip().lower()] = ver.strip()
    for mod, pkg in [("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
                     ("matplotlib", "matplotlib"), ("nbformat", "nbformat"),
                     ("nbclient", "nbclient"), ("ipykernel", "ipykernel")]:
        try:
            m = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 -- report any import problem
            (fail if mod in ("numpy", "scipy", "pandas", "matplotlib") else warn)(
                f"cannot import {mod}: {e}  ->  pip install -r requirements.txt")
            continue
        have = getattr(m, "__version__", "?")
        want = pins.get(pkg)
        if want and have != want:
            warn(f"{mod} {have} (requirements.txt pins {want}; usually fine, but pin it if "
                 f"results differ from the earlier run)")
        else:
            ok(f"{mod} {have}")


def check_conditions(reg: dict, quick: bool) -> None:
    import run_analysis as ra
    from zyldoa import unity, wavio

    conds = {n: c for n, c in reg["conditions"].items() if c.get("enabled", True)}
    print(f"\n[2] Data folders and session discovery ({len(conds)} enabled conditions)")
    claimed: dict[Path, list[str]] = defaultdict(list)
    roots: set[Path] = set()
    for name, c in conds.items():
        root = _resolve(c["data_root"])
        roots.add(root)
        if not root.is_dir():
            fail(f"{name}: data_root does not exist: {root}")
            continue
        try:
            sessions = ra.discover_sessions(root, only=c.get("only"), exclude=c.get("exclude"),
                                            duplicates=c.get("duplicates", "latest"))
        except Exception as e:  # noqa: BLE001
            fail(f"{name}: session discovery failed under {root}: {e}")
            continue
        if not sessions:
            fail(f"{name}: no sessions under {root} match only={_as_list(c.get('only'))} "
                 f"exclude={_as_list(c.get('exclude'))}")
            continue
        ok(f"{name:20s} {len(sessions):2d} session(s)")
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
            if len(owners) == 0:
                warn(f"{f.name}: not analysed by any condition (no WAV, or matches no filter)")
            elif len(owners) > 1:
                fail(f"{f.name}: claimed by {len(owners)} conditions: {', '.join(owners)}")
    n_claimed = sum(1 for v in claimed.values() if len(v) == 1)
    (ok if n_claimed == n_total else warn)(
        f"{n_claimed} of {n_total} session folders assigned to exactly one condition "
        f"(the rings recording has 56)")

    if quick:
        print("\n[4] Per-session WAV / clip-log checks skipped (--quick)")
        return
    print("\n[4] Zylia WAV headers and clip logs")
    bad = 0
    for folder in sorted(claimed, key=lambda p: p.name):
        wavs = wavio.list_wavs(folder)
        problems, notes = [], []          # problems = FAIL (run would break), notes = WARN
        dur_min = float("nan")
        try:
            with wavio.open_recording(folder) as rec:
                if rec.n_channels != EXPECTED_CHANNELS:
                    problems.append(f"{rec.n_channels} channels (expected {EXPECTED_CHANNELS})")
                if rec.sample_rate != EXPECTED_RATE:
                    notes.append(f"{rec.sample_rate} Hz (expected {EXPECTED_RATE})")
                dur_min = rec.n_frames / rec.sample_rate / 60
            for w in wavs:
                with wavio.ZyliaWav(w) as zw:
                    have = w.stat().st_size
                    need = zw.data_offset + zw.data_bytes
                    if have < need:
                        notes.append(f"{w.name} is {have:,} bytes but its header says {need:,}: "
                                     "truncated copy? re-copy it from the backup if possible")
        except Exception as e:  # noqa: BLE001
            problems.append(f"WAV unreadable: {e}")
        n_trials = None
        try:
            log = unity.parse_clip_log(folder, verbose=False)
            n_trials = len(log["trial"])
            if n_trials not in (120, 240):
                notes.append(f"clip log has {n_trials} trials (rings sessions have 120, "
                             f"outer sessions 240)")
        except Exception as e:  # noqa: BLE001
            problems.append(f"clip log unreadable: {e}")
        if problems:
            bad += 1
            fail(f"{folder.name}: " + "; ".join(problems + notes))
        elif notes:
            bad += 1
            warn(f"{folder.name}: " + "; ".join(notes))
        else:
            ok(f"{folder.name[:60]:60s} {dur_min:5.1f} min, {n_trials} trials")
    if not bad:
        print(f"  all {len(claimed)} sessions look complete")


def check_output(reg: dict) -> None:
    print("\n[5] Output folders")
    conds = {n: c for n, c in reg["conditions"].items() if c.get("enabled", True)}
    data_roots = {_resolve(c["data_root"]).resolve() for c in conds.values()}
    outs = {"output_root": _resolve(reg["output_root"])} if reg.get("output_root") else {}
    for name, c in conds.items():
        outs[f"{name} results"] = _resolve(c["results_dir"])
        outs[f"{name} figures"] = _resolve(c["figures_dir"])
    for label, p in outs.items():
        rp = p.resolve()
        for d in data_roots:
            if rp == d or d in rp.parents:
                fail(f"{label} ({p}) is inside the data folder {d}; outputs must go elsewhere")
    root = outs.get("output_root") or next(iter(outs.values())).parent.parent
    drive = Path(root.anchor) if root.anchor else root
    if not drive.exists():
        fail(f"output drive {drive} does not exist (output_root = {root})")
        return
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".write_test_{uuid.uuid4().hex[:8]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        ok(f"can write to {root}")
    except Exception as e:  # noqa: BLE001
        fail(f"cannot write to {root}: {e}")
        return
    free_gb = shutil.disk_usage(root).free / 1e9
    (ok if free_gb >= 5 else warn)(f"{free_gb:,.0f} GB free on {drive} "
                                   "(caches + figures need a few GB at most)")
    existing = [p for p in (root / "results").glob("*/summary.json")] if (root / "results").is_dir() else []
    if existing:
        print(f"  note: {len(existing)} condition(s) already have results here; FORCE = False "
              "reuses them, so re-runs take minutes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions-file", default="conditions.json")
    ap.add_argument("--quick", action="store_true", help="skip per-session WAV/clip-log checks")
    a = ap.parse_args()
    cf = _resolve(a.conditions_file)
    print(f"Registry: {cf}")
    reg = json.loads(cf.read_text(encoding="utf-8"))
    roots = sorted({c["data_root"] for c in reg["conditions"].values() if c.get("enabled", True)})
    print(f"Data root(s): {', '.join(roots)}")
    print(f"Output root : {reg.get('output_root', '(per-condition results_dir)')}")

    check_packages()
    check_conditions(reg, quick=a.quick)
    check_output(reg)

    print("\n" + "=" * 74)
    if WARNS:
        print(f"{len(WARNS)} warning(s) (the pipeline can still run; check they are expected):")
        for w in WARNS:
            print(f"  - {w}")
    if FAILS:
        print(f"{len(FAILS)} problem(s) to fix before running the pipeline:")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed" + (" (see warnings above)" if WARNS else "")
          + ". The pipeline will read and write the folders listed at the top.")


if __name__ == "__main__":
    main()
