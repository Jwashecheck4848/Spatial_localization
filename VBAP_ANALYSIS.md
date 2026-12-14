# Rings after acoustic treatment, VBAP only (2026-12-12/13): what this branch analyses and what changed

Branch `rings-post-treatment-vbap`, built on `rings-post-treatment`. The Dec 3 mono pipeline
(`conditions_post_treatment.json`, `pipeline_post_treatment.ipynb`) is unchanged and still runs
the same way.

| | Location |
|---|---|
| Data (read only) | `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_VBAP` |
| Output (new folder) | `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_VBAP_output` |
| Mono reference (read only) | `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_output\results\{sounds,fphon}_ring_mono` |
| Notebook | `pipeline_post_treatment_vbap.ipynb` |

## 1. The recording (read from the clip logs)

| session | recorded | SourceType | sounds | trials | WAV |
|---|---|---|---|---|---|
| `pink_noise_monomount_0` | Dec 12 17:06 | Mono (channels 25-36) | pink noise | 120 = 12 speakers × 10, el 0, az 0-330 | one |
| `Sounds_0_VBAP` | Dec 12 17:40 | Vbp_Dualband | the six 200 ms sounds | 720 = 12 × 6 × 10 | two parts |
| `Sounds_minus20_VBAP`, `Sounds_plus20_VBAP` | Dec 13 | Vbp_Dualband | the six 200 ms sounds | 720 each | two parts |
| `female_phonemes_{minus20,0,plus20}_VBAP` | Dec 13 | Vbp_Dualband | the ten phonemes | 120 each | one |

Same layout as the Dec 3 mono run (`POST_TREATMENT_ANALYSIS.md`), except:

1. **No mono rings.** The Dec 3 run fitted the Zylia mount on the pink noise of the 36 mono ring
   positions. Here the only physical-speaker data is `pink_noise_monomount_0`: the 12 speakers of
   the 0° ring.
2. **The −20° ring is logged correctly** (el −20, 1.30 m; angles and SourcePositionXYZ agree), so
   the Dec 3 truth override is not needed. `check_paths_vbap.py` confirms each session's logged
   elevation matches the ring in its folder name.
3. `Sounds_minus20_VBAP`'s first clip starts 25 s into the take instead of ~8 s. The aligner fits
   the clock offset per session, so this needs nothing.

## 2. The mount from one ring

A rigid rotation fitted on 12 positions round one ring is well determined in yaw and tilt. On the
Dec 3 data, fitting only the el-0 ring's pink noise gives a mount 1.4° from the 36-position fit,
and the ±20° rings then miss by 3.2° / 4.5° (36-position fit: 3.4° / 3.7°).

What one ring cannot tell is whether **elevation is mirrored**. With every truth at el 0, a mount
R and its mirror image `diag(1, 1, −1) @ R` give identical misses on the ring, and the SVD in
`calibrate.fit_mounting_rotation` returns one of the two arbitrarily. The mirror scores every
+20° phantom as −20°. On the Dec 3 data it would have put both ±20° rings about 40° off.

Fix: the mount source sets `"elevation_handedness": "upright"`.
`calibrate.enforce_upright` keeps the solution whose Zylia up axis points up (`R[2][2] > 0`), as
every three-ring fit so far has found (tilt < 1°). With positions at several elevations the
data decide, and it only reports. It is a new function, and `run_post_treatment.run` calls it
only when the key is set, so the Dec 3 registry is unaffected.

Two things in the run check the result against data that do span three elevations:

* `mount_consistency_check` on `sounds_ring_vbap`: a rotation fitted on the 36 VBAP phantom
  directions themselves, and its angle to the applied mount. It also absorbs any systematic
  rendering rotation, so it is an upper bound. A mirrored mount would show ~60°.
* The notebook's elevation table: each VBAP ring's median corrected elevation must have the sign
  of its logged elevation.

The el-0 physical ring reads ~8° low (`RINGS_ANALYSIS.md` 4.5). A rotation cannot absorb a
ring-wide elevation offset, so the offset stays in the mount source's residual and does not tilt
the mount. Since only this ring was available, the mount cannot be checked against physical ±20°
speakers. The VBAP self-fit above is the substitute.

## 3. Conditions (`conditions_post_treatment_vbap.json`)

| condition | sessions | mount |
|---|---|---|
| `pn_mount_mono` | `pink_noise_monomount_0` | **mount source**: rotation on the 12 el-0 positions, upright rule, tol 30° (keeps all 12) |
| `sounds_ring_vbap` | the three `Sounds_*_VBAP` | from `pn_mount_mono` |
| `fphon_ring_vbap` | the three phoneme VBAP sessions | from `pn_mount_mono` |
| `ref_sounds_ring_mono`, `ref_fphon_ring_mono` | Dec 3 results, **read only** | their own (Dec 3) |

The `ref_*` conditions are `"enabled": false` with `"reference_only": true`. `run_all` skips
them, `load_condition` refuses to run them, and only the comparisons read their
`all_trials.csv` / `summary.json`. Nothing is written to the Dec 3 folder.

Comparisons (written under the new output folder):

* `inner_sounds_vbap_vs_mono`, `inner_phonemes_vbap_vs_mono`: VBAP − mono on the 36 matched
  ring directions, per sound.
* `mono_el0_pink_dec12_vs_dec03`: physical el-0 pink noise on Dec 12 (the mount session) against
  Dec 3, on 12 cells. A delta near 0 means the two days measure alike, so the VBAP-vs-mono deltas
  are not a day effect. The Dec 12 side is scored with its own mount (in-sample), so it reads a
  little better.
* `compare_all_sounds_vbap.py`: all seven sounds in one table (notebook section 6).

## 4. Code

* `zyldoa/calibrate.py`: new `enforce_upright` (section 2). Existing functions unchanged.
* `run_post_treatment.py`: optional `elevation_handedness` argument / calibration key; adds
  `mount_elevation_handedness` to `summary.json` when used. Default behaviour unchanged.
* New: `conditions_post_treatment_vbap.json`, `check_paths_vbap.py`, `compare_all_sounds_vbap.py`,
  `build_notebook_vbap.py` → `pipeline_post_treatment_vbap.ipynb`,
  `tests/test_vbap_end_to_end.py`, this file.
* Reused unchanged: `zyldoa.mixed_sessions` (the mount session is a single-sound session, so its
  alignment blocks are the 12 speakers, as for the phonemes), `compare_conditions.py`,
  `check_alignment.py` (`--conditions-file conditions_post_treatment_vbap.json`).

`tests/test_vbap_end_to_end.py` builds synthetic sessions named, logged and split like the real
ones, seen through a tilted mount (yaw 7°, pitch 3°, roll −4°). Results: the one-ring mount lands
0.05° from the true mount. When the SVD is forced to return the mirror, the upright rule restores
the same mount, and without the rule the ±20° rings miss by 39°. VBAP misses equal the simulated
render error. The comparisons run, and the reference folder is byte-for-byte unchanged afterwards.
The notebook runs top to bottom. `tests/test_post_treatment_end_to_end.py` (the Dec 3 pipeline)
still passes.

## 5. Check these after a run

| check | where | expected |
|---|---|---|
| Alignment | notebook section 7, or `python check_alignment.py --conditions-file conditions_post_treatment_vbap.json` | 720/720 per Sounds session, 120/120 per phoneme session and the mount session; `ambig` F; nothing EXCLUDED |
| Split joins | section 2 "Split recordings" | three joins, `jump_ms` within a few ms, `ok` True |
| Mount | section 2 "Mount from the 0° ring" | small, even residual round the ring (the ring reading a few degrees low is expected); `up_axis_z` ≈ +1; the angle to the Dec 3 mount a degree or two if the Zylia was not moved |
| VBAP self-fit | same cell, `mount_consistency_check` | a few degrees at most. Tens of degrees: stop, the mount is wrong |
| Elevation sign | section 2 elevation table | "Elevation sign OK on every ring" |
| Day check | section 4, `mono_el0_pink_dec12_vs_dec03` | pink-noise delta near 0 |
| 4000 Hz tone | as before | above the first-order limit: comparison only (`ra.MAX_RELIABLE_HZ = 2000.0` drops it) |

## 6. How to run

```
python check_paths_vbap.py                                   # ~1 min
python tests/test_vbap_end_to_end.py                         # optional, ~2-4 min, synthetic data
python run_post_treatment.py --conditions-file conditions_post_treatment_vbap.json
python check_alignment.py --conditions-file conditions_post_treatment_vbap.json
```

Or open `pipeline_post_treatment_vbap.ipynb` and Run All. The first pass reads ~24 GB, about the
size of the Dec 3 run (7.7 minutes on the lab PC). Every session is cached, so re-runs take well
under a minute.
