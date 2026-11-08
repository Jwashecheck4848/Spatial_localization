"""End-to-end check of the rings branch on SYNTHETIC recordings (no Teba access needed).

Builds sessions named and logged like the real Objective_localization_rings data:

  * pink_noise_{minus20,0,plus20}_mono / _VBAP   -- 12 azimuths per ring, one ring per session
  * pink_noise_outer_mono / pink_noise_outer_VBAP180, applause_outer_*, female_phonemes_outer_*
    -- the 24 real outer speaker directions (signed azimuths, 2-3 m). As on Teba, the VBAP180
    logs give the UNROTATED speaker direction as SourcePositionAzimuth and an XYZ rotated 180 deg
    for every position but the first. The VBAP180 audio is rendered rotated 180 deg in azimuth
    (how the phantoms were set up in Unity) -- except, in the phoneme session, the first
    position, which is played unrotated so the per-position truth flag gets exercised.
  * female_phonemes_outer_mono whose CSV is named pink_noise_outer_mono___... (as on Teba)

renders each trial as a rigid-sphere plane wave on the ZM-1's 19 capsules, then runs the real
conditions.json (paths redirected to a temp folder) through run_analysis, compare_conditions
and compare_all_sounds, and checks:

  * every session lands in the right condition, phonemes recognised despite the CSV name
  * one mount from the three pink-noise rings (identity + reflection), small misses everywhere
  * the outer VBAP conditions are scored against the rotated direction (logged_rot180), the
    truth check confirms it and flags the one unrotated phoneme position
  * the outer mount-consistency check finds no mount change
  * inner comparisons are matched (36 directions); outer ones pooled (no shared direction)

    python tests/test_rings_end_to_end.py        (~3-6 min, writes to a temp folder)
"""
from __future__ import annotations

import csv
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
import run_analysis as ra  # noqa: E402
import compare_conditions as cc  # noqa: E402
import compare_all_sounds as cas  # noqa: E402
from zyldoa import geometry  # noqa: E402
from test_newdata_end_to_end import plane_wave_burst, write_wav24, FS  # noqa: E402

REPS = 3
RING_AZ = list(range(0, 360, 30))
# the real outer-speaker directions (SourcePositionAzimuth/Elevation/Distance in the clip logs)
OUTER = [(-14.1345, -22.3185, 246), (64.8764, -22.1088, 271), (-100.6177, -20.5376, 248),
         (108.5081, -16.2561, 253), (-125.302, -14.142, 281), (158.794, -13.457, 236),
         (-162.591, -5.217, 215), (-56.873, -3.254, 278), (-41.389, 4.925, 305),
         (36.848, 5.246, 277), (-151.925, 14.226, 260), (-131.767, 16.654, 266),
         (-14.604, 23.095, 253), (88.543, 23.534, 267), (-83.133, 27.252, 269),
         (121.739, 26.131, 261), (-107.774, 27.873, 266), (-58.564, 30.479, 280),
         (59.5, 54.155, 209), (178.691, 33.7, 205), (-119.227, 31.11, 275),
         (38.36, 35.59, 273), (131.994, 53.665, 204), (-36.837, 62.1, 205)]
PHONEMES = ["Ah", "Ba", "Fa", "Ka", "La", "Ma", "Pa", "Ra", "Sa", "Za"]


def _xyz(az_cw, el, r_cm, rot180=False):
    a, e, r = np.radians(az_cw), np.radians(el), r_cm / 100.0
    x, y, z = r * np.cos(e) * np.sin(a), r * np.sin(e), r * np.cos(e) * np.cos(a)
    if rot180:
        x, z = -x, -z
    return f"{x:.6f};{y:.6f};{z:.6f}"


def make_session(root: Path, folder: str, positions, seed: int, *, vbap=False, xyz180=False,
                 clip="01_pink_noise.wav", phonemes=False, csv_name=None, render_err_deg=0.0,
                 render_rot180=None):
    """render_rot180: None, 'all', or 'except_first' (positions whose AUDIO is played 180 deg
    away in azimuth from the logged direction)."""
    rng = np.random.default_rng(seed)
    d = root / folder
    d.mkdir(parents=True)
    trials = []                                   # (position index, clip name, duration)
    for p in range(len(positions)):
        for k in range(REPS):
            if phonemes:
                trials.append((p, PHONEMES[k] + ".wav", float(rng.uniform(0.33, 0.52))))
            else:
                trials.append((p, clip, 0.2))
    u, t = [], 7.4
    for _, _, dur in trials:
        u.append(t)
        t += dur + 3.0 if phonemes else 3.2
    u = np.array(u)
    wav_on = u * 1.00012 + 3.1
    total = int((wav_on[-1] + 8) * FS)
    x = (rng.standard_normal((total, 19)) * 10 ** (-80 / 20)).astype(np.float32)
    # small fixed per-position rendering error for VBAP (rotation about a random axis)
    perturb = {}
    for p in range(len(positions)):
        v = rng.standard_normal(3); v /= np.linalg.norm(v)
        perturb[p] = v * np.radians(render_err_deg)
    rows = []
    for i, (p, cn, dur) in enumerate(trials):
        az_cw, el, r_cm = positions[p]
        rot_audio = render_rot180 == "all" or (render_rot180 == "except_first" and p > 0)
        az_play = az_cw + 180.0 if rot_audio else az_cw
        src = geometry.azel_to_unit(-az_play, el)  # identity mount, Zylia azimuth is CCW
        if vbap and render_err_deg:
            w = perturb[p]; th = np.linalg.norm(w); kx = w / th
            src = (src * np.cos(th) + np.cross(kx, src) * np.sin(th)
                   + kx * (kx @ src) * (1 - np.cos(th)))
        burst = plane_wave_burst(src, int(dur * FS), rng)
        burst *= 10 ** (rng.uniform(-36, -30) / 20) / (np.sqrt(np.mean(burst ** 2)) + 1e-12)
        s = int(round(wav_on[i] * FS))
        x[s:s + len(burst)] += burst.astype(np.float32)
        rot = xyz180 and p > 0                     # Teba: first position's XYZ is not rotated
        rows.append({"SourceType": "Vbp_Dualband" if vbap else "Mono",
                     "SpeakerChannelIndex": p, "SpeakerChannel": (p + 1) if len(positions) > 12 else 26 + p,
                     "SourcePositionXYZ": _xyz(az_cw, el, r_cm, rot),
                     "SourcePositionAzimuth": az_cw, "SourcePositionElevation": el,
                     "SourcePositionDistance": r_cm, "ClipNumber": PHONEMES.index(cn[:-4]) if phonemes else 0,
                     "ClipRepetition": 0 if phonemes else i % REPS, "ClipName": cn,
                     "DateTime": "2026__11_06__14_21_07", "ClipStart": f"{u[i]:.6f}",
                     "ClipEnd": f"{u[i] + dur:.6f}"})
    write_wav24(d / "Take_20261106_142107.wav", x.astype(np.float64))
    with open(d / (csv_name or f"{folder}___.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def build_data(data: Path):
    ring = {"minus20": (-20, 130), "0": (0, 140), "plus20": (20, 140)}
    seed = 100
    for tag, (el, r) in ring.items():
        pos = [(az, el, r) for az in RING_AZ]
        make_session(data, f"pink_noise_{tag}_mono___2026__11_03__19_54_{seed % 60:02d}", pos, seed); seed += 1
        make_session(data, f"pink_noise_{tag}_VBAP___2026__11_05__13_41_{seed % 60:02d}", pos, seed,
                     vbap=True, render_err_deg=4.0); seed += 1
    make_session(data, "pink_noise_outer_mono___2026__11_06__14_21_07", OUTER, 201)
    make_session(data, "pink_noise_outer_VBAP180___2026__11_06__15_26_29", OUTER, 202,
                 vbap=True, xyz180=True, render_err_deg=4.0, render_rot180="all")
    make_session(data, "female_phonemes_outer_mono___2026__11_06__14_45_53", OUTER, 203,
                 phonemes=True, csv_name="pink_noise_outer_mono___2026__11_06__14_45_53___.csv")
    make_session(data, "female_phonemes_outer_VBAP180___2026__11_06__15_04_48", OUTER, 204,
                 vbap=True, xyz180=True, phonemes=True, render_err_deg=4.0,
                 render_rot180="except_first")
    make_session(data, "applause_outer_mono___2026__11_06__13_43_20", OUTER, 205, clip="applause_200ms.wav")
    make_session(data, "applause_outer_VBAP180___2026__11_08__14_20_09", OUTER, 206, vbap=True,
                 xyz180=True, clip="applause_200ms.wav", render_err_deg=4.0, render_rot180="all")


def temp_registry(tmp: Path, data: Path) -> Path:
    reg = json.loads((ROOT / "conditions.json").read_text(encoding="utf-8"))
    out = tmp / "Objective_localization_rings_output"
    reg["output_root"] = str(out)
    for name, c in reg["conditions"].items():
        c["data_root"] = str(data)
        c["results_dir"] = str(out / "results" / name)
        c["figures_dir"] = str(out / "figures" / name)
        c["stim_json"] = str(ROOT / "stimuli.json")
        # no synthetic phoneme / 200 ms-sound rings here
        c["enabled"] = name not in ("fphon_ring_mono", "fphon_ring_vbap",
                                    "newstim_ring_mono", "newstim_ring_vbap")
    p = tmp / "conditions_test.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


def main():
    tmp = Path(tempfile.mkdtemp(prefix="zyl_rings_"))
    try:
        data = tmp / "Objective_localization_rings"
        print("building synthetic sessions ...")
        build_data(data)
        cfile = temp_registry(tmp, data)
        reg = json.loads(cfile.read_text())
        names = [n for n, c in reg["conditions"].items() if c["enabled"]]
        names.sort(key=lambda n: reg["conditions"][n]["calibration"]["mode"] == "external")
        S = {}
        for n in names:
            print("=" * 70, "\nCONDITION", n)
            kw = ra.load_condition(n, cfile)
            S[n] = ra.run(force=True, figures=True, only=kw.pop("only", None),
                          exclude=kw.pop("exclude", None), **kw)

        # sessions -> conditions
        sess = {n: sorted(q.split("___")[0] for q in S[n]["alignment_qc"]) for n in S}
        assert sess["pn_ring_mono"] == ["pink_noise_0_mono", "pink_noise_minus20_mono", "pink_noise_plus20_mono"], sess
        assert sess["pn_ring_vbap"] == ["pink_noise_0_VBAP", "pink_noise_minus20_VBAP", "pink_noise_plus20_VBAP"], sess
        assert sess["fphon_outer_mono"] == ["female_phonemes_outer_mono"], sess
        assert sess["newstim_outer_vbap"] == ["applause_outer_VBAP180"], sess
        assert set(S["fphon_outer_mono"]["corrected_miss_by_stimulus"]) == {"phonemes"}

        # alignment + mount + accuracy
        for n, s in S.items():
            for f, q in s["alignment_qc"].items():
                assert q["n_on_sound"] == q["n_trials"] and not q["ambiguous"], (n, f, q)
            assert not s["alignment_excluded_sessions"], (n, s["alignment_excluded_sessions"])
            assert not any(a["suspect"] for a in s["label_shift_audit"].values()), (n, s["label_shift_audit"])
        print("mount:", S["pn_ring_mono"]["mounting_description"])
        assert "reflection" in S["pn_ring_mono"]["mounting_description"]
        assert len(S["pn_ring_mono"]["calibration_inlier_positions"]) == 36
        for n in ("pn_ring_mono", "pn_outer_mono", "fphon_outer_mono", "newstim_outer_mono"):
            for lab, v in S[n]["corrected_miss_by_stimulus"].items():
                print(f"  {n:20s} {lab:10s} median miss {v['median']} deg (n={v['n']})")
                assert v["median"] < 3.0, (n, lab, v)
        for n in ("pn_ring_vbap", "pn_outer_vbap", "fphon_outer_vbap", "newstim_outer_vbap"):
            for lab, v in S[n]["corrected_miss_by_stimulus"].items():
                print(f"  {n:20s} {lab:10s} median miss {v['median']} deg (n={v['n']})")
                assert v["median"] < 8.0, (n, lab, v)          # 4 deg synthetic render error

        # truth: VBAP180 scored against the logged direction + 180 deg
        for n in ("pn_outer_vbap", "fphon_outer_vbap", "newstim_outer_vbap"):
            assert S[n]["truth_from"] == "logged_rot180"
            tc = S[n]["truth_check"]
            assert len(tc) == 1, (n, tc)
            t = next(iter(tc.values()))
            print(f"  truth check {n}: {t}")
            assert t["n_trials_xyz_disagrees_with_logged"] == 23 * REPS, t
            if n == "fphon_outer_vbap":        # first position played unrotated -> flagged
                assert len(t["positions_flagged"]) == 1 and t["positions_flagged"][0]["best"] in ("logged", "xyz"), t
                assert "except 1 position" in t["verdict"] and "consider" in t["verdict"], t
            else:
                assert min(t["median_miss_by_truth"], key=t["median_miss_by_truth"].get) == "logged_rot180", t
                assert not t["positions_flagged"] and t["verdict"].startswith("OK"), t
        for n in ("pn_outer_mono", "pn_ring_mono", "pn_ring_vbap", "fphon_outer_mono"):
            assert not S[n]["truth_check"], (n, S[n]["truth_check"])
        mc = S["pn_outer_mono"]["mount_consistency_check"]
        print("  outer mount check:", mc)
        assert mc["angle_between_mounts_deg"] < 2.0, mc

        # comparisons: inner and outer separate, written under output_root
        comps = cc.run_all(reg, force=True)
        assert {"inner_pink_vbap_vs_mono", "outer_pink_vbap_vs_mono", "outer_phonemes_vbap_vs_mono",
                "outer_newstim_vbap_vs_mono"} <= set(comps), list(comps)
        assert comps["inner_pink_vbap_vs_mono"]["n_shared_cells"] == 36
        oc = comps["outer_pink_vbap_vs_mono"]
        assert oc["matching"] == "pooled" and oc["n_directions"] == {"pn_outer_vbap": 24, "pn_outer_mono": 24}, oc
        assert oc["elevation_banded_20deg"]
        allc = cas.main(conditions_file=str(cfile))
        assert allc["inner"]["n_shared_cells"] == 36 and allc["outer"]["matching"] == "pooled"
        assert allc["outer"]["delta_orientation"] == "vbap - mono"
        assert allc["outer"]["per_stimulus"]["pink noise"]["delta"]["delta"] > 0   # VBAP worse
        assert set(allc["outer"]["per_stimulus"]) == {"pink noise", "applause", "phonemes"}, allc["outer"]["per_stimulus"].keys()
        out = Path(reg["output_root"])
        for f in allc["outer"]["figures"] + allc["inner"]["figures"]:
            assert Path(f).exists() and str(out) in f, f
        assert (out / "figures" / "pn_outer_mono" / "miss_map.png").exists()
        # other truth choices (run last: they overwrite pn_outer_vbap's results; DOAs cached)
        kw = ra.load_condition("pn_outer_vbap", cfile)
        only, excl = kw.pop("only"), kw.pop("exclude", None)
        kw.pop("truth_from", None)
        s_log = ra.run(force=False, figures=False, only=only, exclude=excl, truth_from="logged", **kw)
        assert s_log["corrected_miss_by_stimulus"]["pink noise"]["median"] > 90, s_log["corrected_miss_by_stimulus"]
        v = next(iter(s_log["truth_check"].values()))["verdict"]
        assert "set" in v and "logged_rot180" in v, v
        s_xyz = ra.run(force=False, figures=False, only=only, exclude=excl, truth_from="xyz", **kw)
        t = next(iter(s_xyz["truth_check"].values()))     # XYZ's unrotated first position is flagged
        assert [p["best"] for p in t["positions_flagged"]] == ["logged_rot180"], t

        print("\nOK: rings + outer conditions behave as intended on synthetic data.")
    finally:
        if os.environ.get("ZYL_KEEP_TMP"):
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
