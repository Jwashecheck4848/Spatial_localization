# Rings after acoustic treatment (2026-12): what this branch analyses and what changed

Branch `rings-post-treatment`, built on `rings-analysis-d-drive`. **No existing file is
changed**: the earlier rings pipeline (`run_analysis.py`, `conditions.json`, `pipeline.ipynb`, ...)
is byte-for-byte the same and still runs. Everything for the new recording is in new files.

| | Location |
|---|---|
| Data (read only) | `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment` |
| Output (new folder) | `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_output` |

## 1. The recording (read from the clip logs)

| session | sounds | trials | WAV |
|---|---|---|---|
| `Sounds_minus20_mono`, `Sounds_0_mono`, `Sounds_plus20_mono` | pink noise, 250 / 1000 / 4000 Hz tones, applause, phone ringing (200 ms) | 720 = 12 speakers × 6 sounds × 10; per speaker the sounds play in turn, 10 each; one clip every 3.2 s (~38.5 min) | two parts: `Take_X.wav` (21.8 min) + `Take_X_1.wav` |
| `female_phonemes_minus20_mono`, `female_phonemes_0_mono`, `Female_phonemes_plus20_mono` | the ten phonemes | 120 = 12 × 10 | one |

All mono (the physical ring speakers, channels 25-36, 12 azimuths 0-330°, one ring per
session). No VBAP or outer sessions yet.

Things in the data the earlier code could not handle:

1. **Several sounds in one session.** `unity.parse_clip_log` gives a session one stimulus
   family. For `Sounds_minus20_mono` (no sound in its folder or CSV name) it fails; for
   `Sounds_0_mono`, whose CSV is named `female_phonemes_0_mono___...csv`, it would have analysed
   all 720 trials as phonemes.
2. **Split WAVs.** Already supported: `wavio.open_recording` reads `Take_X.wav` + `Take_X_1.wav`
   as one recording. New: a check that the parts are contiguous (section 3).
3. **Alignment.** The schedule aligner settles whole-trial ambiguity with the level of each
   block of trials (one block = one speaker before). With six sounds per speaker, the levels
   within a block differ by sound, so that test is meaningless; blocks are now runs of one
   sound at one speaker.
4. **Folder names differ in case** (`Female_phonemes_plus20_mono`); the old filters are
   case-sensitive.
5. **The −20° ring is logged at el 0° / 1.40 m** (angles and `SourcePositionXYZ`), identical
   to the 0° ring. Unity's speaker-position CSV still held the 0° ring when the −20° sessions
   were recorded; the speakers were physically on the −20° ring. The earlier −20° ring was
   logged at el −20°, 1.30 m.

## 2. Conditions (`conditions_post_treatment.json`)

| condition | sessions | mount |
|---|---|---|
| `sounds_ring_mono` | the three `Sounds_*_mono` | **mount source**: rigid rotation fitted on the pink-noise trials of the 36 positions (like `pn_ring_mono` before) |
| `fphon_ring_mono` | the three phoneme sessions | from `sounds_ring_mono` |
| `sounds_ring_vbap`, `fphon_ring_vbap` | *optional*, expected as `Sounds_<ring>_VBAP___...`, `female_phonemes_<ring>_VBAP___...` | from `sounds_ring_mono` |
| `sounds_outer_*`, `fphon_outer_*` | *optional*, expected as `*_outer_mono` / `*VBAP180` (VBAP180 scored at logged azimuth + 180°, as before) | from `sounds_ring_mono` |

* `sounds_*` conditions report each sound separately (`corrected_miss_by_stimulus`, notebook
  section 3), so one condition replaces the earlier `pn_*` + `newstim_*` pair.
* **Optional** conditions are skipped while no folder matches; when VBAP / outer sessions are
  recorded with names like those above, the next run analyses them and the comparisons
  (`inner_sounds_vbap_vs_mono`, ..., and the all-sounds tables) appear. If they are named
  differently, `check_paths_post_treatment.py` warns that a folder is not claimed by any
  condition; adjust that condition's `only` / `exclude`.
* `only` / `exclude` ignore case (`"case_sensitive": true` restores the old behaviour).
* **`truth_overrides`** fixes logged positions without touching the data:

  ```json
  {"folder": "_minus20_", "if_logged_elevation_deg": 0, "elevation_deg": -20, "distance_m": 1.30}
  ```

  Trials logged at el 0 in a folder containing `_minus20_` are scored at el −20°. The distance
  (1.30 m, the −20° ring's distance in the earlier recording) does not change the angular miss.
  A correctly logged session is left alone. `all_trials.csv` keeps the logged value in
  `logged_truth_el`. The run checks the override against the audio (section 4.2).

## 3. Code (all new files)

* `zyldoa/mixed_sessions.py`
  * `parse_clip_log_mixed`: stimulus per trial from ClipName; alignment blocks = runs of one
    sound at one speaker (speaker index, as before, for single-sound sessions).
  * `align_and_classify`: stage 1 with those, same cache files as `pipeline.align_and_classify`
    (so `pipeline.estimate_doa`, `quality`, `viz` read them unchanged).
  * `doa_shift_check`: the DOA cross-check of the alignment, per sound band, grouped by the same
    sound-and-speaker runs. Grouping a whole speaker's six sounds did not work on the real data:
    the 1000 Hz tone sits 10–22° from the noise sounds at some speakers, right at the 15°
    outlier line, so whole runs of 10 trials flipped in and out of "outlier" and hid the shift
    signal. Within one sound at one speaker the 10 trials agree to ~1°.
  * `split_qc` / `split_figure`: for each join between WAV parts, the step in trial-onset
    timing at the join (`jump_ms`: one straight clock line plus a step, fitted robustly to the
    60 on-sound trials on each side), and the share of later trials on sound. Missing or
    repeated audio at the join shows as a step of that size; the synthetic test confirms a
    40 ms gap is flagged.
* `run_post_treatment.py`: `run()` follows `run_analysis.run` step for step and reuses its
  functions (quality, `pipeline.estimate_doa`, mount fit, `summarize`, `truth_check`,
  `mount_consistency_check`, `label_shift_audit`, report); differences are stage 1 above,
  case-insensitive discovery, `truth_overrides` + `truth_override_check`, optional conditions,
  and extra summary keys (`split_qc`, `session_sounds`, `truth_overrides_applied`,
  `truth_override_check`). Thresholds are still `run_analysis.RELIABLE_SNR_DB` and
  `run_analysis.MAX_RELIABLE_HZ`.
* `check_paths_post_treatment.py`: pre-flight check (packages, folders, WAV parts, clip logs,
  sounds per session, ring elevation vs log, output folder).
* `compare_all_sounds_post_treatment.py`: all seven sounds, mono vs VBAP, inner / outer.
* `build_notebook_post_treatment.py` → `pipeline_post_treatment.ipynb`.
* `tests/test_post_treatment_end_to_end.py`: synthetic sessions named, logged and split like
  the real ones (incl. the misnamed CSV, the capital F, the −20° ring logged at 0°, one VBAP
  ring), run through the conditions, comparisons and pre-flight check.
* Reused unchanged: `compare_conditions.py` (takes the registry), `check_alignment.py`
  (`--conditions-file conditions_post_treatment.json`), and the whole `zyldoa` package.

## 4. Check these after a run

### 4.1 Split WAVs

Notebook section 2 / `summary.json` `split_qc`: each `Sounds_*` session has one join (at
~1309 s). `jump_ms` should be within a few ms (the envelope resolution is ~5 ms) and
`on_sound_after` 1.0. `figures\sounds_ring_mono\*_split_join.png` shows the onsets on both
sides of the join.

### 4.2 The −20° ring override

`[OVERRIDE CHECK]` line / notebook section 2 table: median corrected miss against the corrected
position (el −20°) vs against the logged one (el 0°). Expected "OK", with the corrected position
far better. If it ever says "CHECK", the speakers were not where the override says: change or
remove the override in `conditions_post_treatment.json` and re-run (minutes: only the scoring
is redone).

### 4.3 Mount

`sounds_ring_mono` fits one rigid rotation on pink noise at the 36 positions; the notebook shows
its residual per ring. All three rings should fit about equally well (a ring with much larger
residuals means its positions are off).

### 4.4 Alignment

`python check_alignment.py --conditions-file conditions_post_treatment.json`: 720/720 for the
Sounds sessions, 120/120 for phonemes (119/120 for `female_phonemes_minus20_mono`, see section 6),
`ambig` F, no EXCLUDED / CHECK.

### 4.5 4000 Hz tone

kr ≈ 3.6, far above the first-order limit (~1.1 kHz): reported for comparison, not as accuracy.
Set `ra.MAX_RELIABLE_HZ = 2000.0` in the notebook's CONFIG cell to drop it.

## 5. How to run

```
python check_paths_post_treatment.py                 # ~1 min
python tests/test_post_treatment_end_to_end.py       # optional, ~5 min, synthetic data
python run_post_treatment.py                         # every condition (or Run All in the notebook)
python check_alignment.py --conditions-file conditions_post_treatment.json
```

Notebook: open `pipeline_post_treatment.ipynb` and Run All. The first pass reads ~23 GB; on this
PC it took 7.7 minutes. Every session is cached, so re-runs take well under a minute.

## 6. First run on the real data (2026-12-03)

| check | result |
|---|---|
| Alignment | 720/720 in each Sounds session. Phonemes 120/120, 120/120 and 119/120: the first trial of `female_phonemes_minus20_mono` (10.8 s into the recording) has no sound, so it is marked unreliable. Nothing ambiguous, no shift suspected. The phoneme sessions all play at one level, so the DOA shift check settled their alignment (shift 0). |
| Split joins | All three at 1309.18 s. Steps of −0.8, −1.2 and −0.4 ms; every later trial on sound. |
| −20° override | Confirmed. Sounds: 9.0° median miss against el −20°, 24.6° against the logged el 0°. Phonemes: 6.2° vs 22.9°. Pink noise from the −20° ring is estimated at el −22° (median over the 12 speakers, −19.7° to −26.3°). |
| Mount | Rotation fitted on pink noise at all 36 positions: Zylia front → room az 1.4°, el −0.3° (pre-treatment: 2.9°, −0.4°). Reflection, as before. No outliers. |
| Mount residual by ring | −20°: 3.3°, 0°: 8.5°, +20°: 3.7° (median). The 0° ring reads ~8° low in elevation, as in the earlier recording (`RINGS_ANALYSIS.md` 4.5). |
| Phoneme mount check | A mount fitted on the phonemes themselves differs from the applied one by 0.8°. |
| Signal quality | No capsule problems. All three phoneme sessions are noted "spectrum says pure tone ~190 Hz", which is the voice's fundamental. The pre-treatment phoneme sessions got the same note. Nothing is excluded. |

Median corrected miss by sound (degrees). Post-treatment is this run. Pre-treatment is the earlier
rings run in `Objective_localization_rings_output` (`pn_ring_mono`, `newstim_ring_mono`,
`fphon_ring_mono`): same ring speakers, mono, each run with its own pink-noise mount. This is a
quick look, not a matched statistical comparison.

| sound | post-treatment | pre-treatment |
|---|---|---|
| pink noise | 4.5 | 4.8 |
| applause | 5.5 | 5.6 |
| phonemes | 7.0 | 7.3 |
| phone ringing | 14.9 | 15.9 |
| 1000 Hz tone | 17.2 | 29.2 |
| 4000 Hz tone | 16.3 | 18.6 |
| 250 Hz tone | 23.5 | 24.2 |
