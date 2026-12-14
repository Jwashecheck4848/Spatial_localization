"""End-to-end check of the post-treatment VBAP pipeline on SYNTHETIC recordings.

Builds sessions named, logged and split like Objective_localization_rings_post_treatment_VBAP:

  * pink_noise_monomount_0 -- pink noise from 12 physical speakers on the 0 deg ring, MOUNT_REPS
    trials each, all at one level, one WAV, SourceType Mono (the mount session).
  * Sounds_{0,minus20,plus20}_VBAP -- 12 azimuths x 6 sounds, REPS trials of each sound per
    direction in turn, two WAV parts, SourceType Vbp_Dualband, ~4 deg random render error per
    direction; the -20 ring is logged correctly (el -20, 1.30 m).
  * female_phonemes_{0,minus20,plus20}_VBAP -- the ten phonemes, one WAV.

Every trial is a rigid-sphere plane wave on the ZM-1's 19 capsules, seen through a TILTED mount
(yaw 7, pitch 3, roll -4 deg, plus the usual azimuth reflection), so the mount fitted on the 0 deg
ring has to recover the tilt for the +-20 rings to score well. The Dec 3 mono reference is built
the same way as tests/test_post_treatment_end_to_end.py and analysed with
conditions_post_treatment.json into its own folder first.

Checks:
  * the sessions land in pn_mount_mono / sounds_ring_vbap / fphon_ring_vbap; everything aligned
  * the mount from one ring matches the true mount within 1 deg; the Zylia is kept upright
  * if the SVD returns the mirror-image mount, the upright rule replaces it (identical el-0 fit);
    without the rule the +-20 rings would miss by ~40 deg
  * VBAP misses near the render error; each ring's corrected elevation has the right sign
  * the VBAP-vs-mono comparisons run against the reference, which is read but never written
  * check_paths_vbap passes; optionally (nbclient installed) the notebook runs top to bottom

    python tests/test_vbap_end_to_end.py     (~2-4 min, ~1 GB in a temp folder)
    set ZYL_SKIP_NOTEBOOK=1 to skip executing the notebook
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import run_post_treatment as rpt  # noqa: E402
import compare_conditions as cc  # noqa: E402
import compare_all_sounds_vbap as cas  # noqa: E402
from zyldoa import calibrate, geometry  # noqa: E402
import test_post_treatment_end_to_end as tpt  # noqa: E402
from test_post_treatment_end_to_end import (FS, ITI, PHONEMES, RING_AZ, SOUNDS, _xyz, burst,  # noqa: E402
                                            plane_wave, write_wav24_parts)

VBAP_FILE = "conditions_post_treatment_vbap.json"
REPS = 2
PHON_REPS = 5
MOUNT_REPS = 5


def rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


Q_TILT = rot("z", 7.0) @ rot("y", 3.0) @ rot("x", -4.0)      # Zylia frame relative to the room
F = np.diag([1.0, -1.0, 1.0])                                # Zylia azimuth CCW, Unity CW
R_TRUE = F @ Q_TILT.T                                        # room = R_TRUE @ zylia


def make_session(root: Path, folder: str, play_el: float, seed: int, *, kind: str,
                 split: bool, vbap: bool, log_r: int = 140, stamp: str = "2026__12_13__18_00_00"):
    """kind: 'sounds' (6 sounds x REPS per direction), 'phonemes', or 'pink' (mount session)."""
    rng = np.random.default_rng(seed)
    d = root / folder
    d.mkdir(parents=True)
    trials = []                                       # (position, clip, tone_hz, level_db, dur)
    for p in range(len(RING_AZ)):
        if kind == "phonemes":
            for k in range(PHON_REPS):
                trials.append((p, PHONEMES[(p + k) % 10] + ".wav", None, -30, float(rng.uniform(0.33, 0.52))))
        elif kind == "pink":
            for _ in range(MOUNT_REPS):
                trials.append((p, "01_pink_noise.wav", None, -30 + rng.uniform(-0.2, 0.2), 0.2))
        else:
            for clip, hz, lev in SOUNDS:
                for _ in range(REPS):
                    trials.append((p, clip, hz, lev + rng.uniform(-0.3, 0.3), 0.2))
    u, t = [], 7.4
    for *_, dur in trials:
        u.append(t)
        t += dur + 1.2 if kind == "phonemes" else ITI
    u = np.array(u)
    wav_on = u * 1.00012 + 2.3
    total = int((wav_on[-1] + 4) * FS)
    x = (rng.standard_normal((total, 19)) * 10 ** (-80 / 20)).astype(np.float32)
    perturb = {}
    for p in range(len(RING_AZ)):
        v = rng.standard_normal(3); v /= np.linalg.norm(v)
        perturb[p] = v * np.radians(4.0 if vbap else 0.0)
    rows = []
    for i, (p, clip, hz, lev, dur) in enumerate(trials):
        az = RING_AZ[p]
        room = geometry.azel_to_unit(az, play_el)
        w = perturb[p]; th = np.linalg.norm(w)
        if th:                                         # VBAP render error, in the room
            kx = w / th
            room = room * np.cos(th) + np.cross(kx, room) * np.sin(th) + kx * (kx @ room) * (1 - np.cos(th))
        src = R_TRUE.T @ room                          # what the tilted Zylia sees
        b = plane_wave(src, burst(rng, int(dur * FS), hz))
        b *= 10 ** (lev / 20) / (np.sqrt(np.mean(b ** 2)) + 1e-12)
        s = int(round(wav_on[i] * FS))
        x[s:s + len(b)] += b.astype(np.float32)
        rows.append({"SourceType": "Vbp_Dualband" if vbap else "Mono", "SpeakerChannelIndex": p,
                     "SpeakerChannel": 25 + p, "SourcePositionXYZ": _xyz(az, play_el, log_r),
                     "SourcePositionAzimuth": az, "SourcePositionElevation": play_el,
                     "SourcePositionDistance": log_r, "ClipNumber": 0, "ClipRepetition": 0,
                     "ClipName": clip, "DateTime": stamp,
                     "ClipStart": f"{u[i]:.6f}", "ClipEnd": f"{u[i] + dur:.6f}"})
    cut = int(total * 0.56) if split else None
    names = ["Take_20261213_18_00.wav"] + (["Take_20261213_18_00_1.wav"] if split else [])
    write_wav24_parts([d / n for n in names], x, cut)
    with open(d / f"{folder}___.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def build_vbap_data(data: Path):
    make_session(data, "pink_noise_monomount_0___2026__12_12__17_06_57", 0, 11, kind="pink",
                 split=False, vbap=False, stamp="2026__12_12__17_06_57")
    for k, (ring, el, r) in enumerate((("0", 0, 140), ("minus20", -20, 130), ("plus20", 20, 140))):
        make_session(data, f"Sounds_{ring}_VBAP___2026__12_13__1{k}_00_00", el, 20 + k,
                     kind="sounds", split=True, vbap=True, log_r=r)
        make_session(data, f"female_phonemes_{ring}_VBAP___2026__12_13__2{k}_00_00", el, 30 + k,
                     kind="phonemes", split=False, vbap=True, log_r=r)


def build_reference(tmp: Path) -> Path:
    """Dec 3 mono reference: the post-treatment test's mono sessions through
    conditions_post_treatment.json, into tmp/ref_output."""
    data = tmp / "Objective_localization_rings_post_treatment"
    data.mkdir(parents=True)
    tpt.make_session(data, "Sounds_minus20_mono___2026__12_03__01_40_00", -20, 1, log_el=0)
    tpt.make_session(data, "Sounds_0_mono___2026__12_03__03_00_51", 0, 2)
    tpt.make_session(data, "Sounds_plus20_mono___2026__12_03__14_19_57", 20, 3)
    tpt.make_session(data, "female_phonemes_minus20_mono___2026__12_03__02_27_47", -20, 4,
                     phonemes=True, log_el=0, split=False)
    tpt.make_session(data, "female_phonemes_0_mono___2026__12_03__02_49_17", 0, 5, phonemes=True, split=False)
    tpt.make_session(data, "Female_phonemes_plus20_mono___2026__12_03__15_12_33", 20, 6,
                     phonemes=True, split=False)
    reg = json.loads((ROOT / rpt.CONDITIONS_FILE).read_text(encoding="utf-8"))
    out = tmp / "ref_output"
    reg["output_root"] = str(out)
    for name, c in reg["conditions"].items():
        c["data_root"] = str(data)
        c["results_dir"] = str(out / "results" / name)
        c["figures_dir"] = str(out / "figures" / name)
        c["stim_json"] = str(ROOT / "stimuli.json")
    p = tmp / "conditions_ref_test.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    S = rpt.run_all(p, force=True, figures=False)
    assert set(S) == {"sounds_ring_mono", "fphon_ring_mono"}, list(S)
    return out


def temp_registry(tmp: Path, data: Path, ref_out: Path) -> Path:
    reg = json.loads((ROOT / VBAP_FILE).read_text(encoding="utf-8"))
    out = tmp / "Objective_localization_rings_post_treatment_VBAP_output"
    reg["output_root"] = str(out)
    ref_map = {"ref_sounds_ring_mono": "sounds_ring_mono", "ref_fphon_ring_mono": "fphon_ring_mono"}
    for name, c in reg["conditions"].items():
        if c.get("reference_only"):
            c["results_dir"] = str(ref_out / "results" / ref_map[name])
            c["figures_dir"] = str(ref_out / "figures" / ref_map[name])
            c["data_root"] = str(tmp / "Objective_localization_rings_post_treatment")
            continue
        c["data_root"] = str(data)
        c["results_dir"] = str(out / "results" / name)
        c["figures_dir"] = str(out / "figures" / name)
        c["stim_json"] = str(ROOT / "stimuli.json")
    p = tmp / "conditions_vbap_test.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


def tree_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(folder)).encode()); h.update(f.read_bytes())
    return h.hexdigest()


def mount_angle(R_a, R_b) -> float:
    n = 400; k = np.arange(n) + 0.5
    el = np.degrees(np.arcsin(1 - 2 * k / n)); az = np.degrees(np.pi * (1 + 5 ** 0.5) * k) % 360
    a1, e1 = calibrate.apply_mounting({"R": np.asarray(R_a).tolist()}, az, el)
    a2, e2 = calibrate.apply_mounting({"R": np.asarray(R_b).tolist()}, az, el)
    return float(np.median(calibrate.miss_deg(a1, e1, a2, e2)))


def ring_misses(summary: dict) -> dict:
    out = {}
    for k, v in summary["by_position"].items():
        out.setdefault(int(round(v["truth_el"])), []).append(v["corrected"]["median"])
    return {e: round(float(np.median(m)), 2) for e, m in sorted(out.items())}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="zyl_vbap_"))
    try:
        print("building the Dec 3 mono reference (synthetic) ...")
        ref_out = build_reference(tmp)
        ref_digest = tree_digest(ref_out)
        print("building synthetic VBAP sessions ...")
        data = tmp / "Objective_localization_rings_post_treatment_VBAP"
        build_vbap_data(data)
        cfile = temp_registry(tmp, data, ref_out)
        reg = json.loads(cfile.read_text())

        # pre-flight check passes
        import check_paths as cp
        import check_paths_post_treatment as cpt
        import check_paths_vbap as cpv
        cp.FAILS.clear(); cp.WARNS.clear()
        cpt.check_conditions(reg, quick=False)
        cpv.check_mount_and_render(reg)
        cpv.check_reference(reg)
        assert not cp.FAILS, cp.FAILS

        S = rpt.run_all(cfile, force=True, figures=True)
        assert list(S) == ["pn_mount_mono", "sounds_ring_vbap", "fphon_ring_vbap"], list(S)
        sess = {n: sorted(q.split("___")[0] for q in S[n]["alignment_qc"]) for n in S}
        assert sess["pn_mount_mono"] == ["pink_noise_monomount_0"], sess
        assert sess["sounds_ring_vbap"] == ["Sounds_0_VBAP", "Sounds_minus20_VBAP", "Sounds_plus20_VBAP"], sess
        assert sess["fphon_ring_vbap"] == ["female_phonemes_0_VBAP", "female_phonemes_minus20_VBAP",
                                           "female_phonemes_plus20_VBAP"], sess
        for n, s in S.items():
            for f, q in s["alignment_qc"].items():
                assert q["n_on_sound"] == q["n_trials"] and not q["ambiguous"], (n, f, q)
            assert not s["alignment_excluded_sessions"], (n, s["alignment_excluded_sessions"])
            assert not any(a["suspect"] for a in s["label_shift_audit"].values()), (n, s["label_shift_audit"])
            assert not s["truth_overrides_applied"], (n, s["truth_overrides_applied"])
        for f, sq in S["sounds_ring_vbap"]["split_qc"].items():
            assert sq["ok"], (f, sq)

        # the mount from one ring recovers the tilted mount, upright
        m = S["pn_mount_mono"]
        eh = m["mount_elevation_handedness"]
        R_fit = np.array(m["mounting"]["R"])
        ang = mount_angle(R_fit, R_TRUE)
        print("mount:", m["mounting_description"], f"| {ang:.2f} deg from the true mount |", eh)
        assert eh["single_elevation"] and eh["up_axis_z"] > 0.9, eh
        assert ang < 1.0, ang
        assert len(m["calibration_inlier_positions"]) == 12
        assert any("upright rule" in w for w in m["calibration_warnings"]), m["calibration_warnings"]

        # VBAP accuracy, right elevation sign per ring, mount cross-check from the phantoms
        for n in ("sounds_ring_vbap", "fphon_ring_vbap"):
            for lab, v in S[n]["corrected_miss_by_stimulus"].items():
                print(f"  {n:18s} {lab:14s} median miss {v['median']:6.2f} deg (n={v['n']})")
                assert v["median"] < (30.0 if lab == "4000 Hz tone" else 8.0), (n, lab, v)
            print(f"  {n}: median miss by ring {ring_misses(S[n])}")
        import pandas as pd
        d = pd.read_csv(Path(reg["conditions"]["sounds_ring_vbap"]["results_dir"]) / "all_trials.csv")
        d = d[d.reliable & (d.stim_label == "pink noise")]
        for el, g in d.groupby("truth_el"):
            med = float(g.doa_el_cal.median())
            print(f"  pink noise, ring el {el:+g}: corrected elevation {med:+.1f}")
            assert abs(med - el) < 6.0, (el, med)
        mc = S["sounds_ring_vbap"]["mount_consistency_check"]
        print("  VBAP self-fit vs applied mount:", mc)
        assert mc["angle_between_mounts_deg"] is not None and mc["angle_between_mounts_deg"] < 5.0, mc

        # mirror-image SVD: the upright rule replaces it, nothing else changes
        orig = calibrate.select_mount_fit

        def mirrored(pos, mount_model="auto", tol_deg=15.0):
            f = orig(pos, mount_model, tol_deg)
            f = copy.deepcopy(f)
            R = np.diag([1.0, 1.0, -1.0]) @ np.asarray(f["calibration"]["R"], float)
            f["calibration"] = {**f["calibration"], "R": R.tolist(), "det": float(np.sign(np.linalg.det(R)))}
            return f
        calibrate.select_mount_fit = mirrored
        try:
            kw = rpt.load_condition("pn_mount_mono", cfile)
            s_fix = rpt.run(force=False, figures=False, **kw)
            kw_bad = dict(kw); kw_bad.pop("elevation_handedness")
            kw_bad["results_dir"] = Path(str(kw["results_dir"]) + "_no_rule")
            kw_bad["figures_dir"] = Path(str(kw["figures_dir"]) + "_no_rule")
            s_bad = rpt.run(force=True, figures=False, **kw_bad)
        finally:
            calibrate.select_mount_fit = orig
        e2 = s_fix["mount_elevation_handedness"]
        print("  mirrored SVD ->", e2["note"])
        assert e2["flipped"] and e2["up_axis_z"] > 0.9, e2
        assert mount_angle(s_fix["mounting"]["R"], R_fit) < 1e-6
        assert s_fix["per_position_calibration_residual_deg"] == m["per_position_calibration_residual_deg"]
        # ... and without the rule the mirror goes through, flipping every elevation off the ring
        ext = calibrate.apply_mounting
        bad_R = np.array(s_bad["mounting"]["R"])
        assert bad_R[2, 2] < 0
        az_c, el_c = ext({"R": bad_R.tolist()}, d.doa_az.values, d.doa_el.values)
        miss = calibrate.miss_deg(az_c, el_c, d.truth_az.values, d.truth_el.values)
        off = float(np.median(miss[d.truth_el.values != 0]))
        print(f"  without the upright rule (mirror kept): +-20 ring median miss {off:.1f} deg")
        assert off > 30, off
        # restore the good mount source summary for the comparisons below
        S2 = rpt.run_all(cfile, force=False, figures=False)
        assert np.allclose(S2["pn_mount_mono"]["mounting"]["R"], R_fit)

        # comparisons against the read-only reference
        comps = cc.run_all(reg, force=True)
        assert set(comps) == {"inner_sounds_vbap_vs_mono", "inner_phonemes_vbap_vs_mono",
                              "mono_el0_pink_dec12_vs_dec03"}, list(comps)
        assert comps["inner_sounds_vbap_vs_mono"]["n_shared_cells"] == 36
        assert comps["mono_el0_pink_dec12_vs_dec03"]["n_shared_cells"] == 12
        allc = cas.main(conditions_file=str(cfile))
        assert set(allc) == {"inner"} and allc["inner"]["delta_orientation"] == "vbap - mono"
        six = {"pink noise", "250 Hz tone", "1000 Hz tone", "4000 Hz tone", "applause", "phone ringing"}
        assert set(allc["inner"]["per_stimulus"]) == six | {"phonemes"}
        out = Path(reg["output_root"])
        for f in allc["inner"]["figures"] + [g for c in comps.values() for g in c["figures"]]:
            assert Path(f).exists() and str(out) in f, f
        assert tree_digest(ref_out) == ref_digest, "the reference folder was modified"
        try:
            rpt.load_condition("ref_sounds_ring_mono", cfile)
            raise AssertionError("a reference condition could be run")
        except SystemExit as e:
            assert "disabled" in str(e), e

        # the notebook, top to bottom, on this registry (optional)
        if not os.environ.get("ZYL_SKIP_NOTEBOOK"):
            try:
                import nbformat
                from nbclient import NotebookClient
            except ImportError:
                print("  (nbclient not installed: notebook not executed)")
            else:
                nb = nbformat.read(ROOT / "pipeline_post_treatment_vbap.ipynb", as_version=4)
                for cell in nb.cells:
                    if cell.cell_type == "code":
                        cell.source = cell.source.replace(f'CONDITIONS_FILE = "{VBAP_FILE}"',
                                                          f"CONDITIONS_FILE = r\"{cfile}\"")
                NotebookClient(nb, timeout=900, kernel_name="python3",
                               resources={"metadata": {"path": str(ROOT)}}).execute()
                errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
                        if o.get("output_type") == "error"]
                assert not errs, errs
                text = "\n".join(o.get("text", "") if "text" in o else str(o.get("data", {}).get("text/markdown", ""))
                                 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
                assert "Elevation sign OK on every ring" in text, "elevation check did not pass in the notebook"
                assert "All sessions aligned cleanly" in text
                print("  notebook executed without errors")
                assert tree_digest(ref_out) == ref_digest, "the notebook modified the reference folder"

        print("\nOK: post-treatment VBAP pipeline behaves as intended on synthetic data.")
    finally:
        if os.environ.get("ZYL_KEEP_TMP"):
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
