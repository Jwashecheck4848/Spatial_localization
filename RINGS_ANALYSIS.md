# Rings recording (2026-11): what this branch analyses and what changed

Branch `rings-analysis`, built on `newdata-fix` (the trial-alignment fix, per-trial windows and
caches from that branch are unchanged; see `NEWDATA_FIX.md`).

Data: `Z:\JordanWashecheck\Audio_Localization_Jordan\Objective_localization_rings`
Output: `Z:\JordanWashecheck\Audio_Localization_Jordan\Objective_localization_rings_output`
(per-condition `results\<condition>\` and `figures\<condition>\`, plus `results\comparisons\`
and `figures\comparisons\`). Nothing is written to the data folder.

## 1. The recording (read from the 56 clip logs)

| | inner rings | outer speakers |
|---|---|---|
| sessions | 7 sounds × 3 rings × {mono, VBAP} = 42 | 7 sounds × {mono, VBAP180} = 14 |
| positions per session | 12 azimuths (0–330°, every 30°) at one elevation | the 24 outer speakers |
| elevation / distance | −20° at 1.3 m; 0° and +20° at 1.4 m | −22° to +62°, 2.0–3.05 m, irregular |
| trials per session | 120 (10 per position) | 240 (10 per position) |
| clip / interval | 200 ms every 3.2 s (phonemes 0.32–0.53 s, then 3.0 s) | same |

Sounds: pink noise, female phonemes (Ah … Za), 250 / 1000 / **4000** Hz tones, phone ringing,
applause. The inner VBAP sessions place phantom sources at the ring positions (rendered by the
outer speakers); the outer VBAP180 sessions place them at the outer-speaker directions, which
the outer mono sessions play directly. Mono and VBAP sessions use identical positions within
each group, so every comparison is on matched directions.

## 2. Conditions (`conditions.json`)

| group | mono | VBAP | sessions pooled |
|---|---|---|---|
| inner | `pn_ring_mono` (**mount source**) | `pn_ring_vbap` | `pink_noise_{minus20,0,plus20}_{mono,VBAP}` |
| inner | `fphon_ring_mono` | `fphon_ring_vbap` | `female_phonemes_{minus20,0,plus20}_*` |
| inner | `newstim_ring_mono` | `newstim_ring_vbap` | 250/1000/4000 Hz, phone ringing, applause × 3 rings |
| outer | `pn_outer_mono` | `pn_outer_vbap` | `pink_noise_outer_mono` / `pink_noise_outer_VBAP180` |
| outer | `fphon_outer_mono` | `fphon_outer_vbap` | `female_phonemes_outer_*` |
| outer | `newstim_outer_mono` | `newstim_outer_vbap` | `250hz_outer_mono` … / `250hz_tone_VBAP180` …, phone, applause |

* Inner = the three rings pooled per sound; mono and VBAP kept apart. Outer = never pooled with
  the rings. `newstim_*` results are reported per sound (`corrected_miss_by_stimulus`).
* Folder filters were checked against all 56 folder names on Teba: every session lands in
  exactly one condition, with the right sound and render (SourceType). This includes
  `250hz_tone__plus20_VBAP` (double underscore) and the outer tones, whose folders say
  `250hz_outer_mono` / `250hz_tone_VBAP180` (no "outer").
* One mount: rigid rotation fitted on the physical ring pink noise (36 positions, 3 elevations,
  `tol_deg` 30 so every position is kept), applied to every other condition, outer included.
  VBAP error is therefore rendering error.
* Comparisons: VBAP − mono per sound batch and group (`inner_pink_vbap_vs_mono`,
  `outer_pink_vbap_vs_mono`, …) and, in `compare_all_sounds.py`, one table per group covering
  all seven sounds. Positive delta = VBAP localizes worse.

## 3. Code changes

* `zyldoa/unity.py`
  * 4000 Hz tone (`FAMILY_STIM_INDEX` 7; `stimuli.json` entry 7).
  * Stimulus family: ClipName first (the ten phoneme files are now recognised directly), then
    the **folder** name, then the CSV name. Needed because
    `female_phonemes_outer_mono___2026__11_06__14_45_53` holds a CSV named
    `pink_noise_outer_mono___2026__11_06__14_45_53___.csv`; the old order (CSV name before
    folder name) would have analysed it as pink noise. A disagreement is printed as a note.
  * Also returns the direction implied by `SourcePositionXYZ` (see 4.1).
* `run_analysis.py`
  * `truth_xyz_check` (summary.json + `[TRUTH CHECK]` line): for trials whose XYZ and logged
    angles disagree, the median miss against each, and a verdict.
  * `truth_from` condition option: `"logged"` (default) or `"xyz"`. Re-scores without
    recomputing any DOA.
  * `mount_consistency_check` (summary.json + `[mount check]` line) for every condition scored
    with the borrowed mount: a rotation fitted on the condition's own broadband positions,
    compared with the applied one.
  * `all_trials.csv` gains `truth_az_xyz`, `truth_el_xyz`, `miss_corrected_xyz`.
  * `MAX_RELIABLE_HZ` stays 5000 (strict <), so the 4000 Hz tone is in the statistics (see 4.3).
* `compare_conditions.py`: comparisons go under `output_root` (from `conditions.json`); the
  outer layout (about 20 different elevations) gets 20° elevation bands and a per-direction
  VBAP-vs-mono scatter instead of the ring azimuth profile.
* `compare_all_sounds.py`: separate `inner` and `outer` comparisons.
  **Sign fix:** on `newdata-fix` this script passed mono first, so its delta was mono − VBAP
  (its `comparison.json` said `"delta_orientation": "mono - vbap"`) while the notebook text said
  VBAP − mono. It is now VBAP − mono, like the per-batch comparisons. The per-batch
  comparisons (`pink_vbap_vs_mono` etc.) were always VBAP − mono.
* `zyldoa/viz.py`: `miss_map` groups irregular elevations into 20° bands; each arrow still
  starts at its own true direction.
* `zyldoa/stats.py`: phonemes and the 4000 Hz tone in the stimulus display order.
* `check_alignment.py`: default data root is the rings folder; also prints the truth and mount
  checks.
* `build_notebook.py` / `pipeline.ipynb`: rings/outer description; inventory by group and
  render; truth and mount check table; miss by sound as a (group × render) table; miss by ring
  elevation (inner) and 20° band (outer); section 6 = inner and outer mono vs VBAP, one row per
  sound.
* `tests/test_rings_end_to_end.py`: synthetic sessions named and logged like the real ones
  (three pink rings mono + VBAP; outer pink, applause and phonemes mono + VBAP180 with the
  180°-rotated XYZ; the misnamed phoneme CSV), run through the real `conditions.json`, the
  comparisons and `compare_all_sounds`. The notebook was also executed end to end on that
  synthetic output.

## 4. Check these after the first run

### 4.1 Outer VBAP180 sessions: XYZ disagrees with the logged angles

In all seven `*VBAP180` clip logs, `SourcePositionXYZ` is rotated 180° about the vertical
(x and z negated) relative to `SourcePositionAzimuth`, for every position except the first (in
the phoneme session, every trial except the first). In every other session (all mono, all ring
VBAP) the two agree exactly. The logged angles match the outer mono sessions, so they are used
as truth. The run prints, per VBAP180 session, the median miss against both:

```
[TRUTH CHECK] pink_noise_outer_VBAP180___...: 230 trial(s) ... vs logged angles X deg, vs XYZ Y deg -> verdict
```

If the verdict says the audio follows XYZ, add `"truth_from": "xyz"` to the three `*_outer_vbap`
conditions and Run All again (minutes; no DOA recompute). It is worth asking whoever ran Unity
what the "180" means.

### 4.2 Did the Zylia move between recording days?

Mono rings were recorded 11/03–11/04, VBAP rings 11/04–11/05, outer mono 11/06, outer VBAP180
11/06 and 11/08. Every session is scored with the 11/03–04 mount. Check
`mount_consistency_check` for the **mono** outer conditions (notebook section 2, or
`check_alignment.py`): a few degrees or less means one mount is fine. `pn_ring_mono` also
reports `mounting_by_day` (11/03 vs 11/04). For VBAP conditions the self-fit also absorbs any
rendering rotation, so a larger number there is not by itself a mount problem.

### 4.3 4000 Hz tone

kr ≈ 3.6 on the 49 mm sphere, about three times the first-order limit (~1.1 kHz). It is
included in the statistics so mono and VBAP can be compared at that frequency, but its miss
reflects spatial aliasing, not localization accuracy. To drop it everywhere, set
`ra.MAX_RELIABLE_HZ = 2000.0` in the notebook's CONFIG cell.

### 4.4 Alignment

Every session should show all trials on sound: 120/120 for ring sessions, 240/240 for outer
sessions, `ambiguous` False, no `EXCLUDED`. Outer speakers are irregularly spaced (closest
schedule neighbours 17.5° and 19.6° apart, vs 30° on the rings), so the DOA-based shift check
has a little less margin there. If one is EXCLUDED, use the same procedure as before
(`*_onsets.png`, then `accept_alignment` or `alignment_shift_override`).

### 4.5 The el-0 ring

On `newdata-fix`, the physical el-0 speakers read 10–15° low in elevation. The ring sessions
measure this per ring: the notebook's "by elevation" table (inner) shows the miss per ring for
mono and VBAP.

## 5. How to run

```
python tests/test_align_schedule.py          # ~10 s
python tests/test_newdata_end_to_end.py      # ~1-2 min
python tests/test_rings_end_to_end.py        # ~2-4 min
python run_analysis.py --condition pn_ring_mono --no-figures   # mount source first (optional checkpoint)
python check_alignment.py
jupyter notebook pipeline.ipynb              # Run All: every condition + comparisons
```

The first full pass reads 56 WAVs (about 80 GB) from Teba and takes hours; each session is
cached as it finishes, and an interrupted run resumes where it stopped.
