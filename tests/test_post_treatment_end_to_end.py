"""End-to-end check of the post-treatment pipeline on SYNTHETIC recordings.

Builds sessions named, logged and split like Objective_localization_rings_post_treatment:

  * Sounds_{minus20,0,plus20}_mono -- 12 azimuths x 6 sounds (pink noise, 250/1000/4000 Hz
    tones, applause, phone ringing), REPS trials of each sound per speaker in turn, each sound
    at its own level; the WAV is written as TWO parts (Take_X.wav + Take_X_1.wav), split
    mid-session, like Zylia Studio's export.
  * female_phonemes_{minus20,0}_mono and Female_phonemes_plus20_mono (capital F), 12 x PHON_REPS,
    all at one level (as in the real data, so only the DOA shift check can settle alignment).
  * Sounds_0_mono's CSV is named female_phonemes_0_mono___...csv (as in the real data).
  * the -20 ring is PLAYED at el -20 but LOGGED at el 0 / 1.40 m (angles and XYZ), like the
    real -20 sessions recorded with the 0 deg ring's speaker CSV.
  * Sounds_plus20_VBAP / female_phonemes_plus20_VBAP: one VBAP ring (4 deg render error) so the
    optional conditions and the comparisons run.

renders every trial as a rigid-sphere plane wave on the ZM-1's 19 capsules (identity mount),
runs conditions_post_treatment.json (paths redirected to a temp folder) through
run_post_treatment, compare_conditions and compare_all_sounds_post_treatment, and checks:

  * every session lands in the right condition; outer conditions are skipped (not recorded)
  * every trial carries its own sound; all 720-style sessions aligned, no shift suspected
  * the two WAV parts join seamlessly (split_qc), and a copy with 40 ms of audio removed at the
    join IS flagged
  * the truth override moves the -20 ring to el -20, the audio confirms it, and without the
    override those positions miss by ~20 deg
  * one mount from the pink noise of the three rings; small misses for every sound
  * check_paths_post_treatment passes on the synthetic data

    python tests/test_post_treatment_end_to_end.py     (~3-5 min, ~1 GB in a temp folder)
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import eval_legendre

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import run_post_treatment as rpt  # noqa: E402
import compare_conditions as cc  # noqa: E402
import compare_all_sounds_post_treatment as cas  # noqa: E402
from zyldoa import geometry, mixed_sessions  # noqa: E402
from test_newdata_end_to_end import _b, FS  # noqa: E402

REPS = 2
PHON_REPS = 5                   # >= 3 per speaker: the DOA shift check needs groups of 3
ITI = 1.6                       # shorter than the real 3.2 s to keep the files small
RING_AZ = list(range(0, 360, 30))
SOUNDS = [("01_pink_noise.wav", None, -30), ("250hz200ms.wav", 250.0, -24),
          ("1000hz200ms.wav", 1000.0, -27), ("4000hz200ms.wav", 4000.0, -33),
          ("applause_200ms.wav", None, -36), ("phone_ringing_200ms.wav", None, -39)]
PHONEMES = ["Ah", "Ba", "Fa", "Ka", "La", "Ma", "Pa", "Ra", "Sa", "Za"]


def plane_wave(src_unit, sig, order=12):
    """19-capsule pressures of a plane wave carrying mono signal `sig` from `src_unit`."""
    n = len(sig)
    f = np.fft.rfftfreq(n, 1 / FS)
    kr = 2 * np.pi * f / geometry.SPEED_OF_SOUND * geometry.ZM1_RADIUS_M
    cosg = geometry.capsule_unit_vectors() @ src_unit
    H = np.zeros((len(f), len(cosg)), complex)
    for k in range(order + 1):
        H += (2 * k + 1) * _b(k, kr)[:, None] * eval_legendre(k, cosg)[None, :]
    return np.fft.irfft(np.fft.rfft(sig)[:, None] * H, n=n, axis=0)


def burst(rng, n, tone_hz):
    t = np.arange(n) / FS
    if tone_hz:
        s = np.sin(2 * np.pi * tone_hz * t + rng.uniform(0, 2 * np.pi))
    else:
        S = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / FS)
        S[(f < 100) | (f > 6000)] = 0
        s = np.fft.irfft(S, n=n)
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.005 * FS))
    return s * ramp


def write_wav24_parts(paths, x, split_at=None):
    """Write float array x (n, ch) as 24-bit WAV(s); `split_at` = sample index of the join."""
    cuts = [0, len(x)] if split_at is None else [0, split_at, len(x)]
    for p, a, b in zip(paths, cuts[:-1], cuts[1:]):
        nch = x.shape[1]
        nbytes = (b - a) * nch * 3
        with open(p, "wb") as fh:
            fh.write(b"RIFF" + struct.pack("<I", 36 + nbytes) + b"WAVE")
            fh.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, nch, FS, FS * nch * 3, nch * 3, 24))
            fh.write(b"data" + struct.pack("<I", nbytes))
            for c0 in range(a, b, 1 << 18):
                blk = np.clip(x[c0:min(b, c0 + (1 << 18))], -1, 1 - 1 / 8388608)
                ints = np.round(blk * 8388608).astype(np.int32).ravel()
                by = np.empty((ints.size, 3), np.uint8)
                by[:, 0] = ints & 0xFF; by[:, 1] = (ints >> 8) & 0xFF; by[:, 2] = (ints >> 16) & 0xFF
                fh.write(by.tobytes())


def _xyz(az_cw, el, r_cm):
    a, e, r = np.radians(az_cw), np.radians(el), r_cm / 100.0
    return f"{r * np.cos(e) * np.sin(a):.6f};{r * np.sin(e):.6f};{r * np.cos(e) * np.cos(a):.6f}"


def make_session(root: Path, folder: str, play_el: float, seed: int, *, phonemes=False,
                 log_el=None, log_r=140, csv_name=None, split=True, vbap=False, drop_ms=0.0):
    """One ring session. Audio from (az, play_el); the CSV logs (az, log_el or play_el)."""
    rng = np.random.default_rng(seed)
    d = root / folder
    d.mkdir(parents=True)
    log_el = play_el if log_el is None else log_el
    trials = []                                       # (position, clip, tone_hz, level_db, dur)
    for p in range(len(RING_AZ)):
        if phonemes:
            for k in range(PHON_REPS):
                trials.append((p, PHONEMES[(p + k) % 10] + ".wav", None, -30, float(rng.uniform(0.33, 0.52))))
        else:
            for clip, hz, lev in SOUNDS:
                for _ in range(REPS):
                    trials.append((p, clip, hz, lev + rng.uniform(-0.3, 0.3), 0.2))
    u, t = [], 7.4
    for *_, dur in trials:
        u.append(t)
        t += dur + 1.2 if phonemes else ITI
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
        src = geometry.azel_to_unit(-az, play_el)       # identity mount, Zylia azimuth is CCW
        w = perturb[p]; th = np.linalg.norm(w)
        if th:
            kx = w / th
            src = src * np.cos(th) + np.cross(kx, src) * np.sin(th) + kx * (kx @ src) * (1 - np.cos(th))
        b = plane_wave(src, burst(rng, int(dur * FS), hz))
        b *= 10 ** (lev / 20) / (np.sqrt(np.mean(b ** 2)) + 1e-12)
        s = int(round(wav_on[i] * FS))
        x[s:s + len(b)] += b.astype(np.float32)
        rows.append({"SourceType": "Vbp_Dualband" if vbap else "Mono", "SpeakerChannelIndex": p,
                     "SpeakerChannel": 25 + p, "SourcePositionXYZ": _xyz(az, log_el, log_r),
                     "SourcePositionAzimuth": az, "SourcePositionElevation": log_el,
                     "SourcePositionDistance": log_r, "ClipNumber": 0, "ClipRepetition": 0,
                     "ClipName": clip, "DateTime": "2026__12_03__01_40_00",
                     "ClipStart": f"{u[i]:.6f}", "ClipEnd": f"{u[i] + dur:.6f}"})
    cut = int(total * 0.56) if split else None
    if split and drop_ms:
        n_drop = int(drop_ms / 1000 * FS)               # audio LOST at the join
        x = np.concatenate([x[:cut], x[cut + n_drop:]])
    names = ["Take_20261203_01_39.wav"] + (["Take_20261203_01_39_1.wav"] if split else [])
    write_wav24_parts([d / n for n in names], x, cut)
    with open(d / (csv_name or f"{folder}___.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def build_data(data: Path):
    make_session(data, "Sounds_minus20_mono___2026__12_03__01_40_00", -20, 1, log_el=0)
    make_session(data, "Sounds_0_mono___2026__12_03__03_00_51", 0, 2,
                 csv_name="female_phonemes_0_mono___2026__12_03__03_00_51___.csv")
    make_session(data, "Sounds_plus20_mono___2026__12_03__14_19_57", 20, 3)
    make_session(data, "female_phonemes_minus20_mono___2026__12_03__02_27_47", -20, 4,
                 phonemes=True, log_el=0, split=False)
    make_session(data, "female_phonemes_0_mono___2026__12_03__02_49_17", 0, 5, phonemes=True, split=False)
    make_session(data, "Female_phonemes_plus20_mono___2026__12_03__15_12_33", 20, 6,
                 phonemes=True, split=False)
    make_session(data, "Sounds_plus20_VBAP___2026__12_04__10_00_00", 20, 7, vbap=True)
    make_session(data, "female_phonemes_plus20_VBAP___2026__12_04__11_00_00", 20, 8,
                 phonemes=True, split=False, vbap=True)


def temp_registry(tmp: Path, data: Path) -> Path:
    reg = json.loads((ROOT / rpt.CONDITIONS_FILE).read_text(encoding="utf-8"))
    out = tmp / "Objective_localization_rings_post_treatment_output"
    reg["output_root"] = str(out)
    for name, c in reg["conditions"].items():
        c["data_root"] = str(data)
        c["results_dir"] = str(out / "results" / name)
        c["figures_dir"] = str(out / "figures" / name)
        c["stim_json"] = str(ROOT / "stimuli.json")
    p = tmp / "conditions_test.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


def main():
    tmp = Path(tempfile.mkdtemp(prefix="zyl_post_treatment_"))
    try:
        data = tmp / "Objective_localization_rings_post_treatment"
        print("building synthetic sessions ...")
        build_data(data)
        cfile = temp_registry(tmp, data)
        reg = json.loads(cfile.read_text())

        # pre-flight check passes on the synthetic data
        import check_paths as cp
        import check_paths_post_treatment as cpt
        cpt.check_conditions(reg, quick=False)
        assert not cp.FAILS, cp.FAILS

        S = rpt.run_all(cfile, force=True, figures=True)
        assert set(S) == {"sounds_ring_mono", "fphon_ring_mono", "sounds_ring_vbap", "fphon_ring_vbap"}, list(S)
        sess = {n: sorted(q.split("___")[0] for q in S[n]["alignment_qc"]) for n in S}
        assert sess["sounds_ring_mono"] == ["Sounds_0_mono", "Sounds_minus20_mono", "Sounds_plus20_mono"], sess
        assert sess["fphon_ring_mono"] == ["Female_phonemes_plus20_mono", "female_phonemes_0_mono",
                                           "female_phonemes_minus20_mono"], sess
        assert sess["sounds_ring_vbap"] == ["Sounds_plus20_VBAP"], sess

        # every trial carries its own sound (incl. the session with the phoneme-named CSV)
        six = {"pink noise", "250 Hz tone", "1000 Hz tone", "4000 Hz tone", "applause", "phone ringing"}
        assert set(S["sounds_ring_mono"]["corrected_miss_by_stimulus"]) == six, S["sounds_ring_mono"]["corrected_miss_by_stimulus"]
        for f, counts in S["sounds_ring_mono"]["session_sounds"].items():
            assert len(counts) == 6 and set(counts.values()) == {12 * REPS}, (f, counts)
        assert set(S["fphon_ring_mono"]["corrected_miss_by_stimulus"]) == {"phonemes"}

        # alignment, split joins, audit
        for n, s in S.items():
            for f, q in s["alignment_qc"].items():
                assert q["n_on_sound"] == q["n_trials"] and not q["ambiguous"], (n, f, q)
            assert not s["alignment_excluded_sessions"], (n, s["alignment_excluded_sessions"])
            assert not any(a["suspect"] for a in s["label_shift_audit"].values()), (n, s["label_shift_audit"])
        for f, sq in S["sounds_ring_mono"]["split_qc"].items():
            j = sq["joins"][0]
            print(f"  split {f}: {j}")
            assert sq["ok"] and abs(j["jump_ms"]) < 3.0 and j["on_sound_after"] == 1.0, (f, sq)
        assert len(S["sounds_ring_mono"]["split_qc"]) == 3

        # truth override: -20 ring logged at el 0, scored at el -20, confirmed by the audio
        ov = S["sounds_ring_mono"]["truth_overrides_applied"]
        assert list(ov) == ["Sounds_minus20_mono___2026__12_03__01_40_00"], ov
        o = next(iter(ov.values()))
        assert o["n_trials"] == o["n_total"] == 12 * 6 * REPS and o["logged_elevation_deg"] == [0.0], o
        for n in ("sounds_ring_mono", "fphon_ring_mono"):
            chk = S[n]["truth_override_check"]
            assert len(chk) == 1 and next(iter(chk.values()))["override_confirmed"], (n, chk)
            print(f"  {n}: {next(iter(chk.values()))['verdict']}")
            assert set(S[n]["by_elevation"]) == {"-20", "0", "20"}, S[n]["by_elevation"]
        assert not S["sounds_ring_vbap"]["truth_overrides_applied"]      # plus20 only: nothing to fix
        import pandas as pd
        d = pd.read_csv(Path(reg["conditions"]["sounds_ring_mono"]["results_dir"]) / "all_trials.csv")
        m20 = d[d.folder.str.contains("minus20")]
        assert (m20.truth_el == -20).all() and (m20.logged_truth_el == 0).all()

        # mount + accuracy
        print("mount:", S["sounds_ring_mono"]["mounting_description"])
        assert len(S["sounds_ring_mono"]["calibration_inlier_positions"]) == 36
        for n in ("sounds_ring_mono", "fphon_ring_mono", "sounds_ring_vbap", "fphon_ring_vbap"):
            for lab, v in S[n]["corrected_miss_by_stimulus"].items():
                print(f"  {n:18s} {lab:14s} median miss {v['median']:6.2f} deg (n={v['n']})")
                lim = 30.0 if lab == "4000 Hz tone" else (3.0 if "mono" in n else 8.0)
                assert v["median"] < lim, (n, lab, v)

        # comparisons (VBAP present for one ring only)
        comps = cc.run_all(reg, force=True)
        assert set(comps) == {"inner_sounds_vbap_vs_mono", "inner_phonemes_vbap_vs_mono"}, list(comps)
        assert comps["inner_sounds_vbap_vs_mono"]["n_shared_cells"] == 12
        allc = cas.main(conditions_file=str(cfile))
        assert set(allc) == {"inner"} and allc["inner"]["delta_orientation"] == "vbap - mono"
        assert set(allc["inner"]["per_stimulus"]) == six | {"phonemes"}
        out = Path(reg["output_root"])
        for f in allc["inner"]["figures"]:
            assert Path(f).exists() and str(out) in f, f
        figs = Path(reg["conditions"]["sounds_ring_mono"]["figures_dir"])
        assert len(list(figs.glob("*_split_join.png"))) == 3 and (figs / "miss_map.png").exists()

        # without the override the -20 ring is ~20 deg off (re-scored from the caches)
        kw = rpt.load_condition("sounds_ring_mono", cfile)
        kw["truth_overrides"] = None
        s_raw = rpt.run(force=False, figures=False, **kw)
        bad = [v["corrected"]["median"] for k, v in s_raw["by_position"].items() if "minus20" in k]
        print(f"  without the override: -20 ring median miss {np.median(bad):.1f} deg")
        assert np.median(bad) > 12, bad

        # a join with 40 ms of audio missing is flagged
        gap_root = tmp / "gap"
        make_session(gap_root, "Sounds_0_mono___2026__12_05__00_00_00", 0, 9, drop_ms=40.0)
        (tmp / "gap_results").mkdir()
        meta = mixed_sessions.align_and_classify(gap_root / "Sounds_0_mono___2026__12_05__00_00_00",
                                                 tmp / "gap_results", force=True)
        print("  40 ms gap:", meta["split_qc"])
        assert not meta["split_qc"]["ok"], meta["split_qc"]

        print("\nOK: post-treatment pipeline behaves as intended on synthetic data.")
    finally:
        if os.environ.get("ZYL_KEEP_TMP"):
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
