# Rings recording (2026-11): what this branch analyses and what changed

Branch `rings-analysis-d-drive` = `rings-analysis` with its paths moved to the local copy of the
data (below). `rings-analysis` is built on `newdata-fix` (the trial-alignment fix, per-trial
windows and caches from that branch are unchanged; see `NEWDATA_FIX.md`).

Data: `D:\Audio_Localization_Jordan\Objective_localization_rings`
Output: `D:\Audio_Localization_Jordan\Objective_localization_rings_output`
(per-condition `results\<condition>\` and `figures\<condition>\`, plus `results\comparisons\`
and `figures\comparisons\`). Nothing is written to the data folder.

### 0. Data location (branch `rings-analysis-d-drive`, 2026-11-15)

The Teba share (`Z:\JordanWashecheck\...`) and the machine that mapped it are no longer
available. The recording was recovered, malware-scanned and copied to
`D:\Audio_Localization_Jordan\Objective_localization_rings` on the analysis PC. The copy has all 56
session folders with the same names as on Teba, each holding one `Take_*.wav` and one clip-log
CSV (the female_phonemes_outer_mono CSV still carries the pink-noise name; handled as before).
All 56 land in exactly one condition with the unchanged `only`/`exclude` filters.

What changed on this branch (paths only; no analysis code or parameters changed):

* `conditions.json`: every `data_root`, `results_dir`, `figures_dir` and `output_root` now
  points under `D:\Audio_Localization_Jordan\`.
* `check_alignment.py`: `--data-root` defaults to the data root in `conditions.json` instead of
  a hard-coded Z: path.
* `check_paths.py` (new): pre-flight check of the data and output folders, the WAV headers
  (19 ch, 48 kHz, file not truncated) and the clip logs (120/240 trials), in seconds.
* Notebook / docs text updated to the new location.

There is no `Objective_localization_rings_output` on D: yet, so the first run creates it and
computes every session from the WAVs (the data is now on a local disk, so it should be faster
than over the network). `D:\Audio_Localization_Jordan\ObjectiveLocalizationRings` (no
underscores) holds folders with the same 56 names; the pipeline does not read it. If the data
moves again, change the `D:\Audio_Localization_Jordan` prefix in `conditions.json` and run
`python check_paths.py`.

The 24 compiled files in `zyldoa/__pycache__/` were tracked by git, so every run rewrote tracked
files and blocked `git checkout` / `git pull`. They are untracked on this branch and
`.gitignore` covers `__pycache__/`. (Coming from a clone of `main` that has already been run,
discard them first: `git checkout -- zyldoa/__pycache__`.)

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
outer speakers), so inner mono and VBAP share all 36 directions. The outer speakers are the
VBAP loudspeakers themselves: a phantom placed exactly at one of them would just play that
speaker, so the outer VBAP180 phantoms were rotated 180° in azimuth in Unity (same elevation).
Outer mono and outer VBAP therefore share elevations but no direction.

## 2. Conditions (`conditions.json`)

| group | mono | VBAP | sessions pooled |
|---|---|---|---|
| inner | `pn_ring_mono` (**mount source**) | `pn_ring_vbap` | `pink_noise_{minus20,0,plus20}_{mono,VBAP}` |
| inner | `fphon_ring_mono` | `fphon_ring_vbap` | `female_phonemes_{minus20,0,plus20}_*` |
| inner | `newstim_ring_mono` | `newstim_ring_vbap` | 250/1000/4000 Hz, phone ringing, applause × 3 rings |
| outer | `pn_outer_mono` | `pn_outer_vbap` † | `pink_noise_outer_mono` / `pink_noise_outer_VBAP180` |
| outer | `fphon_outer_mono` | `fphon_outer_vbap` | `female_phonemes_outer_*` |
| outer | `newstim_outer_mono` | `newstim_outer_vbap` | `250hz_outer_mono` … / `250hz_tone_VBAP180` …, phone, applause |

* Inner = the three rings pooled per sound; mono and VBAP kept apart. Outer = never pooled with
  the rings. `newstim_*` results are reported per sound (`corrected_miss_by_stimulus`).
* † All three `*_outer_vbap` conditions use `"truth_from": "logged_rot180"`: each trial is
  scored against its logged direction turned 180° in azimuth (see 4.1).
* Folder filters were checked against all 56 folder names on Teba: every session lands in
  exactly one condition, with the right sound and render (SourceType). This includes
  `250hz_tone__plus20_VBAP` (double underscore) and the outer tones, whose folders say
  `250hz_outer_mono` / `250hz_tone_VBAP180` (no "outer").
* One mount: rigid rotation fitted on the **mono pink noise** of the three rings (36 positions,
  3 elevations, `tol_deg` 30 so every position is kept), then applied unchanged to every other
  sound and condition, inner and outer, mono and VBAP. Nothing else is refitted. VBAP error is
  therefore rendering error. (The Zylia was not touched between recording days; the outer mono
  sessions provide an independent check, 4.2.)
* Comparisons: VBAP − mono per sound batch and group (`inner_pink_vbap_vs_mono`,
  `outer_pink_vbap_vs_mono`, …) and, in `compare_all_sounds.py`, one table per group covering
  all seven sounds. Positive delta = VBAP localizes worse. Inner comparisons use matched
  directions. Outer comparisons (`"match": "pooled"`) compare each side over all of its own
  directions, plus 20° elevation bands (same elevations on both sides) and a per-sound plot
  of miss against elevation.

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
  * `truth_from` condition option: `"logged"` (default), `"logged_rot180"` (azimuth + 180°,
    used for the outer VBAP180 conditions) or `"xyz"`. Re-scores without recomputing any DOA.
  * `truth_check` (summary.json + `[TRUTH CHECK]` line): for the VBAP180 sessions (and any run
    not scored against the plain logged angles), the median miss against all three candidate
    truths, a verdict, and any position the audio places somewhere other than the chosen truth.
  * `mount_consistency_check` (summary.json + `[mount check]` line) for every condition scored
    with the borrowed mount: a rotation fitted on the condition's own broadband positions,
    compared with the applied one.
  * `all_trials.csv` gains `truth_az_xyz`, `truth_el_xyz`, `miss_corrected_xyz`.
  * `MAX_RELIABLE_HZ` stays 5000 (strict <), so the 4000 Hz tone is in the statistics (see 4.3).
* `compare_conditions.py`: comparisons go under `output_root` (from `conditions.json`); a
  `"match": "pooled"` mode for layouts with no shared direction (outer mono vs VBAP180), with
  20° elevation bands and a miss-vs-elevation figure per sound instead of the ring azimuth
  profile.
* `compare_all_sounds.py`: separate `inner` (matched) and `outer` (pooled) comparisons.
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
  (three pink rings mono + VBAP; outer pink, applause and phonemes mono + VBAP180 with
  phantoms played 180° from the logged direction and the XYZ pattern seen on Teba; the
  misnamed phoneme CSV), run through the real `conditions.json`, the comparisons and
  `compare_all_sounds`. One synthetic phoneme position is played unrotated to check that the
  truth check flags it. The notebook was also executed end to end on that synthetic output.

## 4. Check these after the first run

### 4.1 Outer VBAP180 truth: logged direction + 180°

The phantoms were rotated 180° in azimuth in Unity, but `SourcePositionAzimuth/Elevation` in
the VBAP180 logs is the unrotated outer-speaker direction (identical to the outer mono logs).
`SourcePositionXYZ` is rotated, except for the first position (the first trial in the phoneme
session), which was logged unrotated. Scoring therefore uses `logged_rot180` for every trial,
and the run checks it against the other two readings:

```
[TRUTH CHECK] pink_noise_outer_VBAP180___...: scored against 'logged_rot180'. Median corrected
miss by candidate truth: {'logged': ..., 'logged_rot180': ..., 'xyz': ...} -> OK: the audio follows 'logged_rot180'
```

Expected: `OK`, with `logged` around 100°+ and `logged_rot180` near the other VBAP misses. If a
position is listed underneath (for example the first one fitting `logged` or `xyz`), that
position was not played rotated; the verdict then says whether `"truth_from": "xyz"` would fit
the whole session. Changing it re-scores in minutes, without recomputing DOAs.

### 4.2 Did the Zylia move between recording days?

It shouldn't have: the Zylia was not touched between 11/03 and 11/08, so every session is
scored with the one mount from the mono ring pink noise. As a confirmation,
`mount_consistency_check` for the **mono** outer conditions (notebook section 2, or
`check_alignment.py`) fits a mount on the outer speakers alone; it should agree within a few
degrees. `pn_ring_mono` also reports `mounting_by_day` (11/03 vs 11/04). For VBAP conditions
the self-fit also absorbs any rendering rotation, so a larger number there is not a mount
problem.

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
python check_paths.py                        # ~1 min: data + output folders, WAV headers, clip logs
python tests/test_align_schedule.py          # ~10 s
python tests/test_newdata_end_to_end.py      # ~1-2 min
python tests/test_rings_end_to_end.py        # ~2-4 min
python run_analysis.py --condition pn_ring_mono --no-figures   # mount source first (optional checkpoint)
python check_alignment.py
jupyter notebook pipeline.ipynb              # Run All: every condition + comparisons
```

The first full pass reads 56 WAVs (about 80 GB) from `D:\Audio_Localization_Jordan\Objective_localization_rings`
and takes hours; each session is cached as it finishes, and an interrupted run resumes where it
stopped.
