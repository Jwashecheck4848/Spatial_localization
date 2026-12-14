"""Rings analysis for the post-treatment recording (Objective_localization_rings_post_treatment).

Same analysis as `run_analysis.py` on branch rings-analysis-d-drive -- trial alignment, signal
quality, per-trial DOA, one rigid-rotation Zylia mount fitted on the mono ring pink noise,
mount-corrected miss, truth / mount / label-shift checks -- for data recorded differently:

* the six 200 ms sounds (pink noise, 250/1000/4000 Hz tones, applause, phone ringing) share ONE
  session per ring (`Sounds_<ring>_mono`, 720 trials) and the female phonemes have their own
  (`female_phonemes_<ring>_mono`, 120 trials). Stage 1 comes from `zyldoa.mixed_sessions`
  (stimulus per trial, alignment blocks per sound and speaker, split-WAV check); every later
  stage reuses the existing code (`pipeline.estimate_doa`, `quality`, `calibrate`, and the
  summary / truth-check / audit functions of `run_analysis`).
* the long sessions were exported as two WAVs (`Take_X.wav` + `Take_X_1.wav`), read as one.
* folder names differ in case (`Female_phonemes_plus20_mono`), so condition filters
  (`only` / `exclude`) ignore case unless a condition sets "case_sensitive": true.
* `truth_overrides` (conditions_post_treatment.json) corrects logged positions without editing
  the data: the -20 deg ring sessions were logged with the 0 deg ring's positions (el 0, 1.40 m)
  because Unity's speaker-position CSV was not switched before they were recorded; the speakers
  themselves were physically on the -20 deg ring.
* conditions marked "optional" (VBAP / outer sessions not recorded yet) are skipped, not an
  error, while no folder matches them.

Nothing in the existing scripts is changed; this file and conditions_post_treatment.json are
new. The notebook pipeline_post_treatment.ipynb drives `run_all`.

Branch rings-post-treatment-vbap adds one optional calibration key, "elevation_handedness":
"upright", used by conditions_post_treatment_vbap.json (mount fitted on the 0 deg ring only;
see VBAP_ANALYSIS.md). Without it -- as in conditions_post_treatment.json -- nothing changes.
Run another registry with --conditions-file.

Usage:
  python run_post_treatment.py                          # every enabled condition, mount source first
  python run_post_treatment.py --condition sounds_ring_mono --no-figures
  python run_post_treatment.py --force                  # recompute from the WAVs
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import run_analysis as ra
from zyldoa import calibrate, mixed_sessions, pipeline, quality, unity, viz
from zyldoa.wavio import list_wavs

EXP_DIR = Path(__file__).resolve().parent
CONDITIONS_FILE = "conditions_post_treatment.json"


class NoSessions(SystemExit):
    """No session folder matches a condition's filters (yet)."""


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else EXP_DIR / p


def _as_list(x) -> list[str]:
    return [x] if isinstance(x, str) else list(x or [])


def _matches(name: str, only, exclude, case_sensitive: bool = False) -> bool:
    norm = (lambda s: s) if case_sensitive else (lambda s: s.lower())
    n = norm(name)
    if any(norm(tok) not in n for tok in _as_list(only)):
        return False
    return not any(norm(tok) in n for tok in _as_list(exclude))


def discover_sessions(data_root: Path, only=None, exclude=None, duplicates: str = "latest",
                      case_sensitive: bool = False, verbose: bool = True) -> list[Path]:
    """Session folders (a Zylia WAV + one clip-log CSV) whose name contains every `only` token
    and no `exclude` token. Re-takes of the same session (same name up to the trailing
    timestamp, compared case-insensitively) are resolved by `duplicates` as in
    run_analysis.discover_sessions: 'latest' (default), 'earliest' or 'all'."""
    found = []
    for p in sorted(Path(data_root).iterdir()):
        if not p.is_dir() or p.name.startswith(".") or not _matches(p.name, only, exclude, case_sensitive):
            continue
        if not list_wavs(p):
            if verbose:
                print(f"  [skip] {p.name}: no Zylia WAV")
            continue
        if len([c for c in p.glob("*.csv") if not c.name.startswith(".")]) != 1:
            if verbose:
                print(f"  [skip] {p.name}: expected exactly one clip-log CSV")
            continue
        found.append((unity.session_key(p.name).lower(), ra._session_stamp(p.name), p))
    if duplicates == "all":
        return [p for _, _, p in found]
    by_key: dict = {}
    for key, stamp, p in found:
        by_key.setdefault(key, []).append((stamp, p))
    out = []
    for key, takes in by_key.items():
        takes.sort()
        keep = takes[-1] if duplicates == "latest" else takes[0]
        for _, p in takes:
            if p is not keep[1] and verbose:
                print(f"  [duplicate] {p.name}: superseded by {keep[1].name} (duplicates={duplicates})")
        out.append(keep[1])
    return sorted(out, key=lambda p: p.name.lower())


def override_for(folder_name: str, overrides: list[dict] | None) -> dict | None:
    """First truth override whose `folder` substring (case-insensitive) is in the folder name."""
    for ov in overrides or []:
        if str(ov["folder"]).lower() in folder_name.lower():
            return ov
    return None


def apply_truth_override(rows: list[dict], ov: dict | None) -> dict | None:
    """Correct the logged truth of one session's trials in place (before scoring).

    Override keys: `elevation_deg` (and optional `distance_m`) replace the logged values;
    `if_logged_elevation_deg` restricts the change to trials logged at that elevation (so a
    session logged correctly is left alone). The logged elevation is kept in `logged_truth_el`."""
    if ov is None:
        return None
    want = ov.get("if_logged_elevation_deg")
    n = 0
    logged = set()
    for t in rows:
        if str(t.get("trial_truth_el", "")) == "":
            continue
        el = float(t["trial_truth_el"])
        if want is not None and abs(el - float(want)) > 0.5:
            continue
        logged.add(el)
        t["trial_truth_el"] = float(ov["elevation_deg"])
        if ov.get("distance_m") is not None:
            t["trial_truth_r"] = float(ov["distance_m"])
        t["truth_overridden"] = True
        n += 1
    return {"folder_token": ov["folder"], "n_trials": n, "n_total": len(rows),
            "logged_elevation_deg": sorted(logged), "elevation_deg": float(ov["elevation_deg"]),
            "distance_m": ov.get("distance_m"), "note": ov.get("_note", "")}


def run(force: bool = False, figures: bool = True, *, data_root: Path, results_dir: Path,
        figures_dir: Path, external_calibration: dict | None = None,
        stim_classification: dict | None = None, calibration_label: str | None = None,
        mount_model: str = "auto", tol_deg: float = 15.0, only=None, exclude=None,
        duplicates: str = "latest", case_sensitive: bool = False,
        alignment_overrides: dict | None = None, accept_alignment: list | None = None,
        truth_from: str = "logged", truth_overrides: list[dict] | None = None,
        elevation_handedness: str | None = None) -> dict:
    """One condition, end to end. Mirrors run_analysis.run (see the module docstring for what
    differs); `truth_from` works as there ('logged', 'logged_rot180' or 'xyz').

    `elevation_handedness="upright"` (calibration key of the same name; added for the VBAP run,
    whose mount is fitted on the 0 deg ring only): a self-fitted rotation mount keeps the Zylia's
    up axis pointing up (`calibrate.enforce_upright`). None (default) = fitted exactly as before."""
    if truth_from not in ra.TRUTH_SOURCES:
        raise ValueError(f"truth_from must be one of {ra.TRUTH_SOURCES}, not {truth_from!r}")
    data_root, results_dir, figures_dir = Path(data_root), Path(results_dir), Path(figures_dir)
    folders = discover_sessions(data_root, only, exclude, duplicates, case_sensitive)
    if not folders:
        raise NoSessions(f"No session folders under {data_root} match only={_as_list(only)} "
                         f"exclude={_as_list(exclude)}")
    results_dir.mkdir(parents=True, exist_ok=True); figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"Analysing {len(folders)} session(s) under {data_root}")

    # ---- stage 1: trials + stimuli (post-treatment version), alignment overrides --------------
    def _shift_for(name):
        for key, k in (alignment_overrides or {}).items():
            if key.lower() in name.lower():
                return int(k)
        return None
    metas = [mixed_sessions.align_and_classify(f, results_dir, force=force, user_shift=_shift_for(f.name))
             for f in folders]
    accepted = lambda name: any(a.lower() in name.lower() for a in (accept_alignment or []))
    unaligned = sorted(m["folder"] for m in metas
                       if (m.get("alignment_qc") or {}).get("ambiguous") and not accepted(m["folder"])
                       and _shift_for(m["folder"]) is None)
    for f in unaligned:
        print(f"  [EXCLUDED] {f}: trial alignment is ambiguous -> all its trials are marked "
              "unreliable (inspect, then add it to 'accept_alignment' or 'alignment_shift_override')")
    if stim_classification is not None:
        canonical = {int(b): v for b, v in stim_classification.items() if str(b).lstrip("-").isdigit()}
    else:
        canonical = pipeline.reconcile_classification(metas)
    (results_dir / "stimulus_classification.json").write_text(json.dumps(canonical, indent=2))

    # ---- stage 1.5: raw-signal integrity (same as run_analysis) --------------------------------
    per_quality, exclude_map = {}, {}
    for meta, folder in zip(metas, folders):
        qpath = results_dir / f"{meta['tag']}_quality.json"
        npz_q = np.load(meta["npz_path"])
        onset_key = int(np.sum(npz_q["onset_samples"]) % 1_000_000_007)
        q = json.loads(qpath.read_text()) if (qpath.exists() and not force) else None
        if q is None or q.get("schema") != pipeline.CACHE_SCHEMA or q.get("onset_key") != onset_key:
            q = quality.session_quality(folder, npz_q, canonical)
            q["schema"] = pipeline.CACHE_SCHEMA; q["onset_key"] = onset_key
            qpath.write_text(json.dumps(q, indent=2))
        per_quality[meta["folder"]] = q
        bad = sorted({c["capsule"] for c in q.get("capsules", {}).get("capsule_flags", [])
                      if {"hot", "dead"} & set(c["tags"])})
        exclude_map[meta["folder"]] = bad
        if bad:
            print(f"  [quality] {meta['folder']}: excluding capsule(s) {bad} from the encoding")
        elif not q.get("ok", True):
            print(f"  [quality] {meta['folder']}: " + "; ".join(q["issues"][:3]))

    # ---- stage 2: per-trial DOA (unchanged), truth overrides, truth candidates ------------------
    combined, by_folder, overrides_applied = [], {}, {}
    for meta, folder in zip(metas, folders):
        rows = pipeline.estimate_doa(folder, canonical, results_dir, force=force,
                                     exclude_capsules=exclude_map[meta["folder"]])
        for t in rows:
            t["logged_truth_el"] = float(t["trial_truth_el"])
        ov = apply_truth_override(rows, override_for(meta["folder"], truth_overrides))
        if ov is not None:
            overrides_applied[meta["folder"]] = ov
            print(f"  [truth override] {meta['folder']}: {ov['n_trials']}/{ov['n_total']} trials "
                  f"logged at el {ov['logged_elevation_deg']} deg scored at el {ov['elevation_deg']:g} deg")
        lg = mixed_sessions.parse_clip_log_mixed(folder, verbose=False)
        xyz = lg if len(lg["xyz_az"]) == len(rows) else None
        for t in rows:
            t["folder"] = meta["folder"]
            la, le = float(t["trial_truth_az"]), float(t["trial_truth_el"])
            cands = {"logged": (la, le), "logged_rot180": ((la + 180.0) % 360.0, le)}
            i = int(t["trial"])
            if xyz is not None and np.isfinite(xyz["xyz_az"][i]):
                t["truth_az_xyz"] = round(float(xyz["xyz_az"][i]), 2)
                t["truth_el_xyz"] = round(float(xyz["xyz_el"][i]), 2)
                cands["xyz"] = (t["truth_az_xyz"], t["truth_el_xyz"])
            elif truth_from == "xyz":
                raise SystemExit(f"{meta['folder']} trial {i}: no SourcePositionXYZ")
            t["_truth_cands"] = cands
            if truth_from != "logged":
                az_t, el_t = cands[truth_from]
                t["trial_truth_az"], t["trial_truth_el"] = round(az_t, 2), round(el_t, 2)
                if truth_from == "xyz":
                    t["trial_truth_r"] = round(float(xyz["xyz_r"][i]), 3)
            t["truth_az"] = float(t["trial_truth_az"])
            t["truth_el"] = float(t["trial_truth_el"])
            t["radius_m"] = float(t["trial_truth_r"])
            t["position"] = f"{meta['folder']}|az{t['truth_az']:g}|el{t['truth_el']:g}"
            t["reliable"] = ra.reliable(t) and meta["folder"] not in unaligned
        by_folder[meta["folder"]] = (meta, rows)
        combined += rows

    # ---- mount: fit on the calibration sound (self) or apply the mount source's (external) ------
    def _cal_trials(rows):
        if calibration_label:
            sel = [t for t in rows if t["stim_label"] == calibration_label and t["reliable"]]
            if sel:
                return sel
        return [t for t in rows if ra.is_broadband(t["stim_type"]) and t["reliable"]]
    positions, bb_positions, day_of = [], [], {}
    for meta, rows in by_folder.values():
        per_pos: dict[str, list] = {}
        for t in rows:
            per_pos.setdefault(t["position"], []).append(t)
        for pid, prows in sorted(per_pos.items()):
            wb = [t for t in prows if ra.is_broadband(t["stim_type"]) and t["reliable"]]
            if len(wb) >= 3:
                bb_positions.append({"id": pid, "truth_az": float(prows[0]["truth_az"]),
                                     "truth_el": float(prows[0]["truth_el"]),
                                     "meas_az": ra._circmedian([float(t["doa_az"]) for t in wb]),
                                     "meas_el": float(np.median([float(t["doa_el"]) for t in wb]))})
            bb = _cal_trials(prows)
            if not bb and external_calibration is not None:
                bb = [t for t in prows if t["reliable"]]
            if not bb:
                continue
            positions.append({"id": pid, "truth_az": float(prows[0]["truth_az"]),
                              "truth_el": float(prows[0]["truth_el"]),
                              "meas_az": ra._circmedian([float(t["doa_az"]) for t in bb]),
                              "meas_el": float(np.median([float(t["doa_el"]) for t in bb]))})
            day_of[pid] = ra._session_day(meta["folder"])
    if not positions:
        raise SystemExit("No reliable trials to fit or apply a mount to (check the alignment "
                         "and quality messages above)")
    fit = (ra._external_fit(external_calibration, positions) if external_calibration is not None
           else calibrate.select_mount_fit(positions, mount_model, tol_deg=tol_deg))
    if elevation_handedness == "upright" and external_calibration is None:
        fit = calibrate.enforce_upright(fit, positions)
        eh = fit["elevation_handedness"]
        print(f"  [mount] elevation handedness (upright rule): {eh.get('note', '')}; "
              f"Zylia up axis -> room z {eh.get('up_axis_z')}")
    elif elevation_handedness not in (None, "upright"):
        raise ValueError(f"elevation_handedness must be 'upright' or None, not {elevation_handedness!r}")
    inlier_ids = set(fit["inlier_ids"])
    cal = fit["calibration"]
    mount_by_day = calibrate.fit_by_group(positions, day_of) if len(set(day_of.values())) > 1 else None

    for t in combined:
        az, el = float(t["doa_az"]), float(t["doa_el"])
        az_c, el_c = calibrate.apply_mounting(cal, az, el)
        t["doa_az_cal"] = round(float(az_c), 2); t["doa_el_cal"] = round(float(el_c), 2)
        t["in_calibration"] = t["position"] in inlier_ids
        t["miss_raw"] = round(float(calibrate.miss_deg(az, el, t["truth_az"], t["truth_el"])), 2)
        t["miss_corrected"] = round(float(calibrate.miss_deg(az_c, el_c, t["truth_az"], t["truth_el"])), 2)
        if "truth_az_xyz" in t:
            t["miss_corrected_xyz"] = round(float(calibrate.miss_deg(
                az_c, el_c, t["truth_az_xyz"], t["truth_el_xyz"])), 2)
        t["_cand_miss"] = {k: float(calibrate.miss_deg(az_c, el_c, *v))
                           for k, v in t["_truth_cands"].items()}

    # ---- outputs ----------------------------------------------------------------------------
    tags = {m["tag"] for m in metas}
    ra._prune_stale_artifacts(tags, results_dir, figures_dir)
    for p in figures_dir.glob("*_split_join.png"):     # split figures of sessions no longer here
        if p.name[:-len("_split_join.png")] not in tags:
            p.unlink()
    _write_master_csv(results_dir / "all_trials.csv", combined)
    summary = ra.summarize(combined, fit, canonical, mount_by_day=mount_by_day)
    summary["truth_from"] = truth_from
    if fit.get("elevation_handedness"):
        summary["mount_elevation_handedness"] = fit["elevation_handedness"]
    summary["truth_check"] = ra.truth_check(combined, truth_from)
    summary["truth_overrides_applied"] = overrides_applied
    for f, c in summary["truth_check"].items():
        print(f"  [TRUTH CHECK] {f}: scored against '{truth_from}'"
              f"{' (after the truth override)' if f in overrides_applied else ''}. Median corrected "
              f"miss by candidate truth: {c['median_miss_by_truth']} -> {c['verdict']}")
        for pf in c["positions_flagged"]:
            print(f"      position {pf['position']}: the audio fits '{pf['best']}' "
                  f"({pf['miss_by_truth'][pf['best']]} deg) better than '{truth_from}' "
                  f"({pf['miss_by_truth'][truth_from]} deg)")
    summary["truth_override_check"] = truth_override_check(summary["truth_check"], overrides_applied)
    for f, c in summary["truth_override_check"].items():
        print(f"  [OVERRIDE CHECK] {f}: {c['verdict']}")
    if external_calibration is not None:
        summary["mount_consistency_check"] = ra.mount_consistency_check(cal, bb_positions)
        mc = summary["mount_consistency_check"]
        if mc.get("angle_between_mounts_deg") is not None:
            print(f"  [mount check] a mount fitted on this condition's own broadband positions "
                  f"differs from the applied one by {mc['angle_between_mounts_deg']} deg "
                  f"(median miss {mc['median_resid_applied_deg']} deg applied vs "
                  f"{mc['median_resid_self_fit_deg']} deg self-fit, {mc['n_positions']} positions)")
    summary["alignment_qc"] = {m["folder"]: m.get("alignment_qc") for m in metas if m.get("alignment_qc")}
    summary["alignment_excluded_sessions"] = unaligned
    summary["split_qc"] = {m["folder"]: m["split_qc"] for m in metas if m.get("split_qc")}
    summary["session_sounds"] = {m["folder"]: m.get("trials_per_family") for m in metas}
    summary["label_shift_audit"] = ra.label_shift_audit(combined)
    for f, a in summary["label_shift_audit"].items():
        if a.get("suspect"):
            print(f"  [LABEL-SHIFT WARNING] {f}: trial labels look shifted -- within-position "
                  f"scatter by shift {a['scatter_deg']}, rigid-fit residual by shift "
                  f"{a['rigid_fit_resid_by_shift_deg']} (k=0 should be smallest). Inspect the "
                  "onsets figure before trusting this session.")
    summary["signal_quality"] = quality.aggregate(per_quality)
    summary["signal_quality"]["capsules_excluded_by_session"] = {f: b for f, b in exclude_map.items() if b}
    summary["positions"] = [{"folder": m["folder"], "tag": m["tag"], "ground_truth": m["ground_truth"]}
                            for m in metas]
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = ra.generate_report(summary, canonical, fit) + post_treatment_report(summary)
    (results_dir / "report.md").write_text(report, encoding="utf-8")

    if figures:
        def _safe(fn, *a):
            try:
                fn(*a)
            except Exception as e:                       # a plot must never discard the analysis
                print(f"  [warn] figure {getattr(fn, '__name__', fn)} skipped: {e}")
        for meta, folder in zip(metas, folders):
            npz = dict(np.load(meta["npz_path"]))
            _safe(viz.spectrogram_montage, folder, npz, canonical, figures_dir / f"{meta['tag']}_spectrograms.png")
            _safe(viz.onset_validation, meta["folder"], npz, figures_dir / f"{meta['tag']}_onsets.png")
            if meta.get("split_qc"):
                _safe(mixed_sessions.split_figure, meta["folder"], npz, meta["split_qc"],
                      figures_dir / f"{meta['tag']}_split_join.png")
        _safe(viz.doa_vs_truth, combined, figures_dir / "doa_vs_truth.png")
        _safe(viz.miss_by_stim, combined, figures_dir / "miss_by_stimulus.png")
        _safe(viz.miss_map, combined, figures_dir / "miss_map.png")
        _safe(viz.miss_map, combined, figures_dir / "miss_map_tones.png",
              ("250 Hz tone", "1000 Hz tone"), 60.0)
    ra.print_report(summary)
    return summary


def truth_override_check(truth_check: dict, overrides_applied: dict) -> dict:
    """For each overridden session: does the audio fit the corrected position better than the
    logged one? The logged (uncorrected) direction is the 'xyz' candidate here, since the clip
    log's SourcePositionXYZ carries the same wrong position as its angles."""
    out = {}
    for f, ov in overrides_applied.items():
        if not ov["n_trials"]:
            continue
        tc = truth_check.get(f)
        med = (tc or {}).get("median_miss_by_truth", {})
        if "logged" not in med or "xyz" not in med:
            out[f] = {"verdict": "not enough reliable trials to check the override"}
            continue
        good = med["logged"] + 2.0 < med["xyz"]
        out[f] = {"median_miss_corrected_position_deg": med["logged"],
                  "median_miss_as_logged_deg": med["xyz"],
                  "override_confirmed": bool(good),
                  "verdict": (f"OK: the audio fits el {ov['elevation_deg']:g} deg "
                              f"({med['logged']} deg median miss) better than the logged el "
                              f"{ov['logged_elevation_deg']} deg ({med['xyz']} deg)") if good else
                             (f"CHECK: the corrected el {ov['elevation_deg']:g} deg does not fit the "
                              f"audio better ({med['logged']} deg) than the logged el "
                              f"{ov['logged_elevation_deg']} deg ({med['xyz']} deg)")}
    return out


def post_treatment_report(summary: dict) -> str:
    L = ["", "## Post-treatment recording checks", ""]
    if summary.get("session_sounds"):
        L += ["**Sounds per session** (trials):", ""]
        for f, d in summary["session_sounds"].items():
            L.append(f"- `{f}`: " + ", ".join(f"{k} {v}" for k, v in (d or {}).items()))
        L.append("")
    if summary.get("split_qc"):
        L += ["**Split recordings** (two WAV parts read as one; the onset timing must not jump at "
              "the join):", ""]
        for f, s in summary["split_qc"].items():
            for j in s["joins"]:
                L.append(f"- `{f}`: join at {j['join_s']} s, jump {j['jump_ms']} ms, "
                         f"{j['on_sound_after']} of later trials on sound -> "
                         f"{'OK' if j['ok'] else 'CHECK'}")
        L.append("")
    if summary.get("truth_overrides_applied"):
        L += ["**Truth overrides** (logged position corrected before scoring):", ""]
        for f, o in summary["truth_overrides_applied"].items():
            chk = summary.get("truth_override_check", {}).get(f, {}).get("verdict", "")
            L.append(f"- `{f}`: {o['n_trials']}/{o['n_total']} trials logged at el "
                     f"{o['logged_elevation_deg']} deg scored at el {o['elevation_deg']:g} deg. {chk}")
        L.append("")
    return "\n".join(L)


MASTER_COLS = ["folder", "position", "trial", "block", "stim_index", "stim_type", "stim_label",
               "stim_hz", "truth_az", "truth_el", "radius_m", "logged_truth_el", "onset_s",
               "win_start_s", "win_end_s", "inband_snr_db", "reliable", "in_calibration",
               "doa_az", "doa_el", "doa_az_cal", "doa_el_cal", "miss_raw", "miss_corrected",
               "truth_az_xyz", "truth_el_xyz", "miss_corrected_xyz"]


def _write_master_csv(path: Path, rows: list[dict]) -> None:
    """run_analysis's all_trials.csv plus `logged_truth_el` (the elevation in the clip log, before
    any truth override)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_COLS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def load_registry(conditions_file: Path | str = CONDITIONS_FILE) -> dict:
    return json.loads(_resolve(conditions_file).read_text(encoding="utf-8"))


def load_condition(name: str, conditions_file: Path | str = CONDITIONS_FILE) -> dict:
    """A condition of the registry as `run()` keyword arguments (as run_analysis.load_condition,
    plus case_sensitive and truth_overrides). External calibration reads the mount already fitted
    for the source condition, so run that one first (`run_all` orders them)."""
    reg = load_registry(conditions_file)
    conds = reg["conditions"]
    if name not in conds:
        raise SystemExit(f"Unknown condition {name!r}; available: {', '.join(conds)}")
    c = conds[name]
    if not c.get("enabled", True):
        raise SystemExit(f"Condition {name!r} is disabled in {Path(conditions_file).name}")
    kw = {"data_root": _resolve(c["data_root"]), "results_dir": _resolve(c["results_dir"]),
          "figures_dir": _resolve(c["figures_dir"]), "duplicates": c.get("duplicates", "latest"),
          "only": c.get("only"), "exclude": c.get("exclude"),
          "case_sensitive": bool(c.get("case_sensitive", False)),
          "truth_from": c.get("truth_from", "logged"),
          "truth_overrides": c.get("truth_overrides"),
          "alignment_overrides": c.get("alignment_shift_override"),
          "accept_alignment": c.get("accept_alignment")}
    if c.get("stim_json"):
        kw["stim_classification"] = json.loads(_resolve(c["stim_json"]).read_text(encoding="utf-8"))
    cal = c.get("calibration", {})
    kw["mount_model"] = cal.get("mount_model", "auto")
    if cal.get("elevation_handedness"):
        kw["elevation_handedness"] = cal["elevation_handedness"]
    if "tol_deg" in cal:
        kw["tol_deg"] = float(cal["tol_deg"])
    if cal.get("mode") == "external":
        src = conds[cal["source"]]
        src_summary = _resolve(src["results_dir"]) / "summary.json"
        if not src_summary.exists():
            raise SystemExit(f"Condition {name!r} needs the mount from {cal['source']!r}; run that "
                             f"condition first ({src_summary} missing)")
        kw["external_calibration"] = json.loads(src_summary.read_text(encoding="utf-8"))["mounting"]
    else:
        kw["calibration_label"] = cal.get("label")
    return kw


def has_sessions(name: str, conditions_file: Path | str = CONDITIONS_FILE) -> bool:
    c = load_registry(conditions_file)["conditions"][name]
    root = _resolve(c["data_root"])
    return root.is_dir() and bool(discover_sessions(root, c.get("only"), c.get("exclude"),
                                                    c.get("duplicates", "latest"),
                                                    bool(c.get("case_sensitive", False)),
                                                    verbose=False))


def calibration_order(names: list[str], registry: dict) -> list[str]:
    """Mount sources (self-calibrated) before the conditions that borrow their mount."""
    conds = registry["conditions"]
    return sorted(names, key=lambda n: conds[n].get("calibration", {}).get("mode") == "external")


def run_all(conditions_file: Path | str = CONDITIONS_FILE, force: bool = False,
            figures: bool = True, only_condition: str | None = None, extra_only: str | None = None) -> dict:
    """Run every enabled condition (or one), mount source first. Optional conditions with no
    matching folder yet are skipped with a note; a missing session for a required one stops."""
    reg = load_registry(conditions_file)
    names = [n for n, c in reg["conditions"].items() if c.get("enabled", True)]
    if only_condition:
        names = [only_condition]
    summaries = {}
    for name in calibration_order(names, reg):
        c = reg["conditions"][name]
        if c.get("optional") and not has_sessions(name, conditions_file):
            print(f"[skip] {name}: no matching session folder yet (optional condition)")
            continue
        print("=" * 74); print("CONDITION:", name)
        kw = load_condition(name, conditions_file)
        if extra_only:
            kw["only"] = _as_list(kw.get("only")) + [extra_only]
        summaries[name] = run(force=force, figures=figures, **kw)
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", default=None, help="run one condition (default: all enabled)")
    ap.add_argument("--conditions-file", default=CONDITIONS_FILE)
    ap.add_argument("--force", action="store_true", help="recompute from the WAVs, ignore caches")
    ap.add_argument("--no-figures", action="store_true", help="skip figure generation")
    ap.add_argument("--only", default=None, help="extra folder-name filter (smoke tests)")
    a = ap.parse_args()
    run_all(a.conditions_file, force=a.force, figures=not a.no_figures,
            only_condition=a.condition, extra_only=a.only)


if __name__ == "__main__":
    main()
