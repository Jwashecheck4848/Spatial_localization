"""Generate pipeline_post_treatment.ipynb, the notebook for the post-treatment rings recording.

    python build_notebook_post_treatment.py

A thin wrapper over the scripts, like build_notebook.py / pipeline.ipynb (both unchanged): every
enabled condition of conditions_post_treatment.json runs through run_post_treatment.run_all()
(mount source first, optional conditions skipped until recorded), then the QC tables, results,
and the VBAP-vs-mono comparisons once VBAP sessions exist.
"""
from pathlib import Path

import nbformat as nbf

EXP_DIR = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
C = nb.cells


def md(text):
    C.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    C.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# CAVE speaker rings after acoustic treatment — Zylia localization pipeline

> **Branch `rings-post-treatment`** -- analyses `Objective_localization_rings_post_treatment`
> (2026-12): rings of 12 speakers (30° apart) at el −20, 0 and +20.
> Data: `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment` (read only);
> output: `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_output`. Both are
> set in `conditions_post_treatment.json`; `python check_paths_post_treatment.py` confirms them.
> What changed from `rings-analysis-d-drive` and what to check: `POST_TREATMENT_ANALYSIS.md`.

Same analysis as the earlier rings notebook (`pipeline.ipynb`, unchanged), for data recorded in
a different layout:

| session | sounds | trials |
|---|---|---|
| `Sounds_<ring>_mono` | pink noise, 250 / 1000 / 4000 Hz tones, applause, phone ringing: for each speaker, 10 trials of each sound in turn | 720 (two WAV parts) |
| `female_phonemes_<ring>_mono` | the ten female phonemes (Ah … Za) | 120 |

| condition | sessions | mount |
|---|---|---|
| `sounds_ring_mono` | the three `Sounds_*_mono` rings | **fitted here, on the pink-noise trials** (rigid rotation) |
| `fphon_ring_mono` | the three phoneme rings | from `sounds_ring_mono` |
| `sounds_ring_vbap`, `fphon_ring_vbap`, `*_outer_*` | *optional*: run automatically once such sessions are in the data folder | from `sounds_ring_mono` |

* Each trial's sound comes from its clip-log row (ClipName), so one session can hold several
  sounds; results are reported per sound.
* The two WAV parts Zylia Studio exported for each long session are read as one recording; the
  run checks that the trial timing does not jump at the join.
* The −20° ring sessions were logged with the 0° ring's positions (Unity's speaker-position CSV
  was not switched); the speakers were physically at −20°. A `truth_override` in
  `conditions_post_treatment.json` scores them at −20°, and section 2 checks it against the
  audio.

Everything is cached: **Run All** again after an interruption, or set `FORCE = True` to
recompute from the WAVs.
""")

md("## 0. Setup + CONFIG")
code(r"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display

EXP_DIR = Path.cwd()                      # the repo folder (where this notebook lives)
sys.path.insert(0, str(EXP_DIR))
import run_analysis as ra                 # thresholds + shared summary functions
import run_post_treatment as rpt          # this recording's runner
import compare_conditions as cc

# ---- CONFIG: all knobs in one place ----
FORCE              = False                 # True = recompute everything from the WAVs
SHOW_FIGURES       = True
ONLY               = None                  # extra folder-name filter for smoke tests, e.g. "plus20"
ra.RELIABLE_SNR_DB = 6.0                   # min in-band SNR (dB) for a trial's DOA to count
ra.MAX_RELIABLE_HZ = 5000.0                # tones at/above this are excluded (Hz). 4000 Hz passes;
                                           # set 2000 to drop it (kr~3.6: aliasing, not accuracy)

CONDITIONS_FILE = rpt.CONDITIONS_FILE
registry = rpt.load_registry(CONDITIONS_FILE)
res_dir = lambda n: Path(registry["conditions"][n]["results_dir"])
fig_dir = lambda n: Path(registry["conditions"][n]["figures_dir"])
for name, c in registry["conditions"].items():
    if c.get("enabled", True):
        state = ("has sessions" if rpt.has_sessions(name, CONDITIONS_FILE)
                 else "not recorded yet (skipped)" if c.get("optional") else "NO SESSIONS FOUND")
        print(f"{name:20s} {state}")
""")

md(r"""
### Stimuli (authoritative)

Stimulus identity comes from the clip log's ClipName and `stimuli.json`, never from audio
classification (the measured spectra are only used to check the playback, section 2).
""")
code(r"""
stims = json.loads((EXP_DIR / "stimuli.json").read_text())
display(pd.DataFrame([{"stim_index": int(k), "label": v["label"], "type": v["type"],
                       "dominant_hz": v["dominant_hz"]}
                      for k, v in stims.items() if k.isdigit()]).set_index("stim_index"))
""")

md(r"""
### How a direction is computed from the Zylia recording

Unchanged from the earlier rings analysis (`zyldoa/doa.py`; derivation in `METHODS_zylia_doa.md`):

1. **Isolate the trial** (`onsets.align_schedule`): one clock fit maps the clip log's ClipStart
   times onto the recording. Whole-trial ambiguity is settled by the level of each block of
   trials that play the same sound from the same speaker (10 trials here) and by the DOAs
   themselves. Analysis window: each trial's own clip, 20 ms after ClipStart to 20 ms before
   ClipEnd.
2. **Encode to first-order ambisonics** from the 19 capsules, undo the rigid-sphere mode
   strength, and take the **active intensity** direction over the analysis band: 400–1200 Hz
   for broadband sounds, ±1/6 octave around a tone. First order is valid to kr ≈ 1 (≈1.1 kHz);
   the 4000 Hz tone (kr ≈ 3.6) is reported for comparison but measures spatial aliasing. Trials
   with in-band SNR < 6 dB are dropped.
3. **Mount calibration → miss.** One rigid rotation (the Zylia's orientation) is fitted on the
   pink-noise trials of the three mono rings and applied to every condition. **Corrected
   miss** = great-circle angle between the mount-corrected DOA and the true direction.
   **Within-position precision** (scatter of repeats around their own median) is
   calibration-free: a small precision with a large miss is a repeatable bias.

Raw-signal checks (capsule health, clipping, playback vs label) run before any DOA, as before.
""")

md(r"""
## 1. Run all conditions

Each condition runs into its own `results\<name>\` and `figures\<name>\` under
`Objective_localization_rings_post_treatment_output`, mount source (`sounds_ring_mono`) first.
The first pass reads the six sessions (~23 GB) from the data folder; each session is cached as it
finishes, so a re-run takes minutes.
""")
code(r"""
summaries = rpt.run_all(CONDITIONS_FILE, force=FORCE, figures=SHOW_FIGURES, extra_only=ONLY)

frames = []
for name in summaries:
    d = pd.read_csv(res_dir(name) / "all_trials.csv")
    d.insert(0, "condition", name)
    frames.append(d)
trials = pd.concat(frames, ignore_index=True)
GROUP = {n: registry["conditions"][n].get("group", "") for n in summaries}
RENDER = {n: ("vbap" if registry["conditions"][n].get("render") == "vbap" else "mono") for n in summaries}
trials["group"] = trials.condition.map(GROUP); trials["render"] = trials.condition.map(RENDER)
print(len(trials), "trials across", trials.condition.nunique(), "conditions:", list(summaries))
""")

md(r"""
## 2. QC

Inventory, sounds per session, the split-WAV joins, the −20° truth override, the fitted mount,
signal quality, truth / mount checks, trial alignment, an independent estimator cross-check, and
the onset / spectrogram / join figures.
""")
code(r"""
inv = (trials.groupby(["group", "render", "condition"])
       .agg(sessions=("folder", "nunique"), positions=("position", "nunique"),
            n_trials=("trial", "size"), n_reliable=("reliable", "sum"),
            elevations=("truth_el", lambda e: ", ".join(f"{v:+d}" for v in sorted(set(np.round(e).astype(int))))))
       .reset_index())
display(inv)
display(pd.DataFrame({f"{n}: {sess}": counts for n, s in summaries.items()
                      for sess, counts in (s.get("session_sounds") or {}).items()}).T.fillna(0).astype(int))
""")
code(r"""
# Split recordings: each long session was exported as two WAV parts, read as one. If audio were
# missing or repeated at the join, every trial after it would arrive early / late by that much:
# `jump_ms` (the step in onset timing at the join, from one clock line fitted through the 60
# trials on each side) should be within a few ms (the envelope resolution is ~5 ms) and every
# trial after the join on sound.
rows = [{"condition": n, "session": sess, "parts": " + ".join(p["file"] for p in sq["parts"]),
         **{k: j[k] for k in ("join_s", "trials_before", "trials_after", "jump_ms", "on_sound_after", "ok")}}
        for n, s in summaries.items() for sess, sq in (s.get("split_qc") or {}).items() for j in sq["joins"]]
display(pd.DataFrame(rows) if rows else Markdown("No split recordings."))
""")
code(r"""
# -20 deg ring: logged at el 0 (Unity still had the 0 deg ring's speaker CSV), scored at el -20.
# The audio decides: median corrected miss against the corrected position vs against the logged
# one. Expected: the corrected position fits far better ("OK").
rows = []
for n, s in summaries.items():
    for sess, o in (s.get("truth_overrides_applied") or {}).items():
        chk = (s.get("truth_override_check") or {}).get(sess, {})
        rows.append({"condition": n, "session": sess, "trials_corrected": f"{o['n_trials']}/{o['n_total']}",
                     "logged_el": o["logged_elevation_deg"], "scored_el": o["elevation_deg"],
                     "miss_vs_corrected_deg": chk.get("median_miss_corrected_position_deg"),
                     "miss_vs_logged_deg": chk.get("median_miss_as_logged_deg"),
                     "verdict": chk.get("verdict")})
display(pd.DataFrame(rows) if rows else Markdown("No truth override applied."))
""")
code(r"""
for name, s in summaries.items():
    sel = s.get("mount_model_selection") or {}
    cal = registry["conditions"][name].get("calibration", {})
    how = (f"fitted here: `{sel.get('model', 'offset')}` ({sel.get('reason', '')})"
           if cal.get("mode") != "external" else f"applied from `{cal.get('source')}`")
    display(Markdown(
        f"**{name}** — {s['mounting_description']}  \n"
        f"mount: {how}  \n"
        f"calibration outliers: {s['calibration_outlier_positions'] or 'none'}"))
res = summaries.get("sounds_ring_mono", {}).get("per_position_calibration_residual_deg", {})
if res:
    r = pd.Series(res, name="residual_deg").rename_axis("position").reset_index()
    r["ring_el"] = r.position.str.extract(r"\|el(-?\d+)")[0].astype(int)
    display(Markdown("**Mount fit residual per position (pink noise), by ring** — one rigid mount "
                     "should fit all three rings about equally well"))
    display(r.groupby("ring_el").residual_deg.agg(["count", "median", "max"]).round(1))
""")
code(r"""
# Raw-signal integrity roll-up: flagged sessions, capsule exclusions, playback verification
for name, s in summaries.items():
    q = s.get("signal_quality", {})
    display(Markdown(
        f"**{name}** — {q.get('n_flagged', '?')}/{q.get('n_sessions', '?')} sessions flagged; "
        f"persistent capsule suspects: {q.get('persistent_capsule_suspects') or 'none'}; "
        f"capsules excluded: {q.get('capsules_excluded_by_session') or 'none'}"))
    for sess, issues in list(q.get("flagged_sessions", {}).items())[:10]:
        display(Markdown(f"- `{sess}`: " + "; ".join(issues[:4])))
""")
code(r"""
# Truth checks (sessions whose logged angles and SourcePositionXYZ disagree -- here the -20 ring
# after the override, where 'xyz' is the logged el 0 -- and any condition not scored against the
# logged angles, e.g. future VBAP180 sessions) and the mount-consistency check of conditions that
# borrow the mount (for physical speakers it should be within a few degrees).
rows = []
for name, s in summaries.items():
    for sess, t in (s.get("truth_check") or {}).items():
        rows.append({"condition": name, "session": sess, "scored_against": t["truth_from"],
                     **{f"miss_vs_{k}": v for k, v in t["median_miss_by_truth"].items()},
                     "verdict": t["verdict"],
                     "positions_flagged": [f"{p['position']} -> {p['best']}" for p in t["positions_flagged"]]})
display(pd.DataFrame(rows) if rows else Markdown("**No session needed a truth check.**"))
mc = pd.DataFrame([{"condition": n, "render": RENDER[n], **(s.get("mount_consistency_check") or {})}
                   for n, s in summaries.items() if s.get("mount_consistency_check")])
if len(mc):
    display(mc.drop(columns=[c for c in ("self_fit_mount", "note") if c in mc]))
""")
code(r"""
# Trial alignment. n_on_sound should equal n_trials (720 per Sounds session, 120 per phoneme
# session), ambiguous False. label_shift_audit is an independent check from the DOAs:
# within-position scatter and a mount-free rigid-fit residual must be smallest at shift 0.
rows = []
for name, s in summaries.items():
    for sess, q in (s.get("alignment_qc") or {}).items():
        a = (s.get("label_shift_audit") or {}).get(sess, {})
        dc = q.get("doa_check") or {}
        rows.append({"condition": name, "session": sess, "n_on_sound": q.get("n_on_sound"),
                     "n_trials": q.get("n_trials"), "ambiguous": q.get("ambiguous"),
                     "level_dispersion": q.get("block_level_dispersion_db2"),
                     "rival_dispersion": q.get("rival_dispersion_db2"),
                     "doa_check_outliers": dc.get("outliers"), "audit_suspect": a.get("suspect")})
if rows:
    qc = pd.DataFrame(rows)
    display(qc)
    bad = qc[(qc.n_on_sound < 0.9 * qc.n_trials) | qc.ambiguous | qc.audit_suspect.fillna(False)]
    display(Markdown(f"**{len(bad)} session(s) need a look** (weak/ambiguous alignment or audit flag)"
                     if len(bad) else "**All sessions aligned cleanly.**"))
""")
code(r"""
# Estimator cross-check: SH-domain SRP-PHAT vs the production intensity estimator on a sample of
# reliable pink-noise trials. Agreement means conclusions are not an artifact of one algorithm.
from zyldoa import doa as _doa, pipeline as _pl, geometry as _geo
from zyldoa.wavio import open_recording as _open

N_TRIALS = 12
for name in summaries:
    d = pd.read_csv(res_dir(name) / "all_trials.csv")
    d = d[d.reliable & d.in_calibration & (d.stim_label == "pink noise")]
    if not len(d):
        continue
    data_root = Path(registry["conditions"][name]["data_root"])
    take = d.sample(min(N_TRIALS, len(d)), random_state=0)
    diffs = []
    for folder_name, grp in take.groupby("folder"):
        folder = data_root / folder_name
        npz = np.load(res_dir(name) / f"{_pl.folder_tag(folder)}_align.npz")
        wav = _open(folder); sr = wav.sample_rate
        onset_of = dict(zip(npz["trial"].tolist(), npz["onset_samples"].tolist()))
        for _, row in grp.iterrows():
            seg = wav.read(int(onset_of[int(row.trial)]) + int(row.win_start_s * sr),
                           int((row.win_end_s - row.win_start_s) * sr))
            saz, sel = _doa.srp_doa(seg, sr, phat=True)
            a = _geo.azel_to_unit(row.doa_az, row.doa_el); b = _geo.azel_to_unit(saz, sel)
            diffs.append(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        wav.close()
    print(f"{name:>18}: median |SRP - intensity| = {np.median(diffs):5.1f} deg "
          f"(p90 {np.percentile(diffs, 90):5.1f}, n={len(diffs)})")
""")
code(r"""
# QC figures for the first session of each condition (all sessions are in figures\<name>\):
# onsets (orange lines on the bursts), spectrograms (one panel per sound), and, for split
# recordings, the join (onsets on the bursts on both sides of the dashed line).
for name, s in summaries.items():
    tag0 = s["positions"][0]["tag"]
    for suffix in ("onsets", "spectrograms", "split_join"):
        p = fig_dir(name) / f"{tag0}_{suffix}.png"
        if p.exists():
            display(Markdown(f"**{name}** — `{tag0}` {suffix}")); display(Image(str(p)))
""")

md(r"""
## 3. Results — accuracy by sound and ring

Mount-corrected angular miss (median °) over calibration-consistent, reliable trials.
""")
code(r"""
# Where the misses are: heatmap (az x el) + per-ring arrow maps from each TRUE direction to the
# median MEASURED direction (tangential = azimuth error, radial = elevation error).
for name in summaries:
    for fname, sub in (("miss_map.png", "noise-like (pink noise + applause)"),
                       ("miss_map_tones.png", "tones (250 Hz + 1000 Hz; note the wider scale)")):
        p = fig_dir(name) / fname
        if p.exists():
            display(Markdown(f"**{name}** — {sub}")); display(Image(str(p)))
""")
code(r"""
from zyldoa import stats as _st
use = trials[trials.reliable & trials.in_calibration].copy()
use["el"] = np.where(use.group == "outer", 20 * np.round(use.truth_el / 20), np.round(use.truth_el)) + 0.0
order = _st.stim_order(sorted(use.stim_label.unique()))

display(Markdown("**Median corrected miss by sound** (columns: group, render)"))
t = use.pivot_table(index="stim_label", columns=["group", "render"], values="miss_corrected",
                    aggfunc="median").round(1)
display(t.reindex([s for s in order if s in t.index]))
display(use.pivot_table(index="stim_label", columns=["group", "render"], values="miss_corrected",
                        aggfunc="size").reindex([s for s in order if s in t.index]))

for g in ("inner", "outer"):
    sub = use[use.group == g]
    if len(sub):
        display(Markdown(f"**{g}** — median corrected miss by sound and "
                         f"{'ring elevation' if g == 'inner' else '20-deg elevation band (centre)'}"))
        p = sub.pivot_table(index="stim_label", columns=["render", "el"], values="miss_corrected",
                            aggfunc="median").round(1)
        display(p.reindex([s for s in order if s in p.index]))
""")
code(r"""
# Precision vs accuracy: sub-degree precision with a large miss = a systematic bias, not noise.
rows = []
for name, s in summaries.items():
    prec = s["within_position_precision_by_stimulus"]
    for lab, v in s["corrected_miss_by_stimulus"].items():
        rows.append(dict(condition=name, stimulus=lab, miss_deg=v["median"], precision_deg=prec.get(lab), n=v["n"]))
display(pd.DataFrame(rows).set_index(["stimulus", "condition"]).sort_index())
""")
code(r"""
for name in summaries:
    p = fig_dir(name) / "miss_by_stimulus.png"
    if p.exists():
        display(Markdown(f"**{name}**")); display(Image(str(p)))
""")

md(r"""
## 4. VBAP vs mono comparisons

Matched (azimuth, elevation) cells for the rings, pooled for the outer speakers; per-sound
deltas with bootstrap 95% CIs; delta = VBAP − mono (positive = virtualization hurts). Skipped
until VBAP sessions have been recorded and analysed. Written to
`...\Objective_localization_rings_post_treatment_output\results\comparisons`.
""")
code(r"""
comparisons = cc.run_all(registry, force=True)        # cheap: recomputed from all_trials.csv
if not comparisons:
    display(Markdown("**No comparison yet** -- the VBAP conditions have no sessions."))
for name, comp in comparisons.items():
    display(Markdown(f"### {name}"))
    display(pd.DataFrame(comp["per_stimulus"]).T)
    for fig in comp.get("figures", []):
        if Path(fig).exists():
            display(Image(fig))
""")

md("## 5. Report")
code(r"""
for name in summaries:
    p = res_dir(name) / "report.md"
    display(Markdown(f"--- \n# Condition: {name}"))
    display(Markdown(p.read_text(encoding="utf-8")))
""")

md(r"""
## 6. All sounds — mono vs VBAP, inner rings and outer speakers separately

`compare_all_sounds_post_treatment.py`: the six 200 ms sounds and the phonemes together, one
row per sound. Positive delta = VBAP localizes worse. Skipped until VBAP sessions exist.
""")
code(r"""
import compare_all_sounds_post_treatment as cas
allc = cas.main()
if not allc:
    display(Markdown("**Nothing to compare yet** (no VBAP results)."))
for group, comp in allc.items():
    pooled = comp.get("matching") == "pooled"
    display(Markdown(f"### {group}: mono vs VBAP "
                     f"({'pooled over all directions' if pooled else str(comp['n_shared_cells']) + ' matched directions'})"))
    display(pd.DataFrame([{"sound": lab, "mono_median_deg": v["mono"]["median"],
                           "vbap_median_deg": v["vbap"]["median"],
                           "delta_vbap_minus_mono": v["delta"]["delta"], "delta_ci95": v["delta"]["ci95"],
                           "significant": v["delta"]["significant"],
                           "n_mono": v["mono"]["n"], "n_vbap": v["vbap"]["n"]}
                          for lab, v in comp["per_stimulus"].items()]).set_index("sound"))
    for fig in comp.get("figures", []):
        if Path(fig).exists():
            display(Image(fig))
""")

md(r"""
## 7. Alignment check (same table as `python check_alignment.py --conditions-file conditions_post_treatment.json`)

Every session should show all trials on sound (720/720 Sounds sessions, 120/120 phoneme
sessions), `ambig` False, and no `EXCLUDED` / `CHECK` flag. The truth-check lines for the −20°
sessions compare the corrected position (`logged`) with the logged one (`xyz`).
""")
code(r"""
import check_alignment
check_alignment.report_current(CONDITIONS_FILE)
""")

out = EXP_DIR / "pipeline_post_treatment.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(C), "cells")
