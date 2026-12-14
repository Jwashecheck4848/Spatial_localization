"""Generate pipeline_post_treatment_vbap.ipynb, the notebook for the post-treatment VBAP run.

    python build_notebook_vbap.py

A thin wrapper over the scripts, like build_notebook_post_treatment.py (unchanged): every enabled
condition of conditions_post_treatment_vbap.json runs through run_post_treatment.run_all()
(mount source first), then the QC tables (incl. the single-ring mount checks), results, and the
VBAP-vs-mono comparisons against the Dec 3 mono results (read only).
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
# CAVE rings after acoustic treatment, VBAP only — Zylia localization pipeline

> **Branch `rings-post-treatment-vbap`** -- analyses `Objective_localization_rings_post_treatment_VBAP`
> (Dec 12-13, 2026): VBAP phantoms at the three ring layouts (12 azimuths, 30° apart, at el −20,
> 0 and +20).
> Data: `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_VBAP` (read only);
> output: `D:\Audio_Localization_Jordan\Objective_localization_rings_post_treatment_VBAP_output`. Both
> are set in `conditions_post_treatment_vbap.json`; `python check_paths_vbap.py` confirms them.
> What changed from `rings-post-treatment` and what to check: `VBAP_ANALYSIS.md`.

Same analysis as the Dec 3 post-treatment notebook (`pipeline_post_treatment.ipynb`, unchanged),
for a run without mono rings:

| session | sounds | trials |
|---|---|---|
| `pink_noise_monomount_0` | pink noise from the 12 **physical** speakers of the 0° ring, 10 trials each | 120 |
| `Sounds_<ring>_VBAP` | pink noise, 250 / 1000 / 4000 Hz tones, applause, phone ringing: for each direction, 10 trials of each sound in turn | 720 (two WAV parts) |
| `female_phonemes_<ring>_VBAP` | the ten female phonemes (Ah … Za) | 120 |

| condition | sessions | mount |
|---|---|---|
| `pn_mount_mono` | `pink_noise_monomount_0` | **fitted here** (rigid rotation on the 12 el-0 positions; elevation handedness by the upright rule) |
| `sounds_ring_vbap` | the three `Sounds_*_VBAP` rings | from `pn_mount_mono` |
| `fphon_ring_vbap` | the three VBAP phoneme rings | from `pn_mount_mono` |
| `ref_sounds_ring_mono`, `ref_fphon_ring_mono` | the Dec 3 mono results, **read only** | their own (Dec 3) |

* **Mount from one ring.** A full ring of azimuths fixes the Zylia's yaw and tilt, but not
  whether elevation is mirrored: a mount and its mirror image through the horizontal plane fit
  el-0 positions equally well, and the mirror would score every +20° phantom at −20°. The mount
  keeps the Zylia upright (its up axis points up), as every three-ring fit so far found. Section 2
  checks the result against the VBAP data, which do span three elevations.
* The −20° ring is logged correctly this time (el −20°), so no truth override is needed.
* Comparisons with mono read the Dec 3 results from
  `Objective_localization_rings_post_treatment_output` and never write there.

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
import run_post_treatment as rpt          # the post-treatment runner (also runs this registry)
import compare_conditions as cc
from zyldoa import calibrate

# ---- CONFIG: all knobs in one place ----
FORCE              = False                 # True = recompute everything from the WAVs
SHOW_FIGURES       = True
ONLY               = None                  # extra folder-name filter for smoke tests, e.g. "plus20"
ra.RELIABLE_SNR_DB = 6.0                   # min in-band SNR (dB) for a trial's DOA to count
ra.MAX_RELIABLE_HZ = 5000.0                # tones at/above this are excluded (Hz). 4000 Hz passes;
                                           # set 2000 to drop it (kr~3.6: aliasing, not accuracy)

CONDITIONS_FILE = "conditions_post_treatment_vbap.json"
registry = rpt.load_registry(CONDITIONS_FILE)
res_dir = lambda n: Path(registry["conditions"][n]["results_dir"])
fig_dir = lambda n: Path(registry["conditions"][n]["figures_dir"])
MOUNT_SOURCE = next(n for n, c in registry["conditions"].items()
                    if c.get("enabled", True) and c.get("calibration", {}).get("mode") != "external")
REFS = [n for n, c in registry["conditions"].items() if c.get("reference_only")]
for name, c in registry["conditions"].items():
    if c.get("enabled", True):
        print(f"{name:22s} {'has sessions' if rpt.has_sessions(name, CONDITIONS_FILE) else 'NO SESSIONS FOUND'}")
for name in REFS:
    have = (res_dir(name) / "all_trials.csv").exists()
    print(f"{name:22s} reference, read only: {'found' if have else 'MISSING (comparisons skipped)'} in {res_dir(name)}")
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

Unchanged from the earlier rings analyses (`zyldoa/doa.py`; derivation in `METHODS_zylia_doa.md`):

1. **Isolate the trial** (`onsets.align_schedule`): one clock fit maps the clip log's ClipStart
   times onto the recording. Whole-trial ambiguity is settled by the level of each block of
   trials that play the same sound in the same direction (10 trials) and by the DOAs themselves.
   Analysis window: each trial's own clip, 20 ms after ClipStart to 20 ms before ClipEnd.
2. **Encode to first-order ambisonics** from the 19 capsules, undo the rigid-sphere mode
   strength, and take the **active intensity** direction over the analysis band: 400–1200 Hz
   for broadband sounds, ±1/6 octave around a tone. First order is valid to kr ≈ 1 (≈1.1 kHz);
   the 4000 Hz tone (kr ≈ 3.6) is reported for comparison but measures spatial aliasing. Trials
   with in-band SNR < 6 dB are dropped.
3. **Mount calibration → miss.** One rigid rotation (the Zylia's orientation) is fitted on the
   pink noise of the 12 physical el-0 speakers (`pn_mount_mono`) and applied to the VBAP
   conditions. **Corrected miss** = great-circle angle between the mount-corrected DOA and the
   logged phantom direction, so for VBAP it is the rendering error plus the measurement error.
   **Within-position precision** (scatter of repeats around their own median) is
   calibration-free: a small precision with a large miss is a repeatable bias.

Raw-signal checks (capsule health, clipping, playback vs label) run before any DOA, as before.
""")

md(r"""
## 1. Run all conditions

Each condition runs into its own `results\<name>\` and `figures\<name>\` under
`Objective_localization_rings_post_treatment_VBAP_output`, mount source (`pn_mount_mono`) first.
The first pass reads the seven sessions (~23 GB) from the data folder; each session is cached as
it finishes, so a re-run takes minutes.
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

Inventory, sounds per session, the split-WAV joins, **the mount (one ring) and the elevation
check**, signal quality, truth / mount checks, trial alignment, an independent estimator
cross-check, and the onset / spectrogram / join figures.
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
# Split recordings: each long Sounds session was exported as two WAV parts, read as one. If audio
# were missing or repeated at the join, every trial after it would arrive early / late by that
# much: `jump_ms` (the step in onset timing at the join, from one clock line fitted through the 60
# trials on each side) should be within a few ms (the envelope resolution is ~5 ms) and every
# trial after the join on sound.
rows = [{"condition": n, "session": sess, "parts": " + ".join(p["file"] for p in sq["parts"]),
         **{k: j[k] for k in ("join_s", "trials_before", "trials_after", "jump_ms", "on_sound_after", "ok")}}
        for n, s in summaries.items() for sess, sq in (s.get("split_qc") or {}).items() for j in sq["joins"]]
display(pd.DataFrame(rows) if rows else Markdown("No split recordings."))
""")

md(r"""
### Mount from the 0° ring

* **Fit:** one rigid rotation on the 12 el-0 positions (median of 10 pink-noise trials each).
  The residual per position should be small and similar all round the ring; the whole ring
  reading a few degrees low is the known el-0 offset of the physical ring (`RINGS_ANALYSIS.md`
  4.5), which a rotation cannot absorb.
* **Elevation handedness:** set by the upright rule (`up_axis_z` ≈ +1).
* **Dec 3 mount:** angle between this mount and the 36-position mount of Dec 3. A degree or two
  means the Zylia did not move between the runs.
* **VBAP self-fit** (`mount_consistency_check`): a rotation fitted on the 36 VBAP phantom
  directions themselves, which span three elevations. Its angle to the applied mount is an upper
  bound on the mount error (it also absorbs any systematic rendering rotation). Tens of degrees
  would mean the mount is wrong.
""")
code(r"""
def angle_between_mounts(cal_a, cal_b, n=400):
    k = np.arange(n) + 0.5                          # Fibonacci sphere in the microphone frame
    el = np.degrees(np.arcsin(1 - 2 * k / n)); az = np.degrees(np.pi * (1 + 5 ** 0.5) * k) % 360
    a1, e1 = calibrate.apply_mounting(cal_a, az, el); a2, e2 = calibrate.apply_mounting(cal_b, az, el)
    return float(np.median(calibrate.miss_deg(a1, e1, a2, e2)))

s0 = summaries[MOUNT_SOURCE]
eh = s0.get("mount_elevation_handedness") or {}
display(Markdown(
    f"**{MOUNT_SOURCE}** — {s0['mounting_description']}  \n"
    f"model: `{(s0.get('mount_model_selection') or {}).get('model')}`; "
    f"elevation handedness: {eh.get('note', 'n/a')} (Zylia up axis → room z = {eh.get('up_axis_z')})  \n"
    f"calibration outliers: {s0['calibration_outlier_positions'] or 'none'}  \n"
    + "  \n".join(f"- {w}" for w in s0.get("calibration_warnings", []))))
r = pd.Series(s0["per_position_calibration_residual_deg"], name="residual_deg").rename_axis("position").reset_index()
r["az"] = r.position.str.extract(r"\|az(-?[\d.]+)")[0].astype(float)
d0 = trials[(trials.condition == MOUNT_SOURCE) & trials.reliable]
med_el = d0.groupby("truth_az").doa_el_cal.median().rename("corrected_el_deg")
display(r.set_index("az").drop(columns="position").join(med_el).sort_index().round(1).T)
print(f"residual median {r.residual_deg.median():.1f} deg, max {r.residual_deg.max():.1f} deg; "
      f"corrected elevation of the el-0 ring: median {med_el.median():+.1f} deg")

for ref in REFS:
    p = res_dir(ref) / "summary.json"
    if p.exists():
        ref_cal = json.loads(p.read_text(encoding="utf-8"))["mounting"]
        print(f"angle between this mount and the Dec 3 mount ({ref}): "
              f"{angle_between_mounts(s0['mounting'], ref_cal):.1f} deg")
        break

mc = pd.DataFrame([{"condition": n, "render": RENDER[n], **(s.get("mount_consistency_check") or {})}
                   for n, s in summaries.items() if s.get("mount_consistency_check")])
if len(mc):
    display(Markdown("**VBAP self-fit vs the applied mount** (upper bound on the mount error)"))
    display(mc.drop(columns=[c for c in ("note",) if c in mc]))
""")
code(r"""
# Elevation check: the median mount-corrected elevation of each VBAP ring should sit near its
# logged elevation (the el-0 offset of a few degrees aside). With a mirrored mount the -20 and
# +20 rings would swap sign -- that is what the upright rule prevents.
v = trials[(trials.render == "vbap") & trials.reliable & trials.in_calibration
           & trials.stim_label.isin(["pink noise", "applause", "phonemes"])]
if len(v):
    t = (v.groupby(["condition", "truth_el"]).doa_el_cal.agg(["median", "count"]).round(1)
         .rename(columns={"median": "corrected_el_median_deg", "count": "n"}).reset_index())
    t["sign_ok"] = [(abs(te) < 1) or (np.sign(m) == np.sign(te)) for te, m in zip(t.truth_el, t.corrected_el_median_deg)]
    display(t)
    display(Markdown("**Elevation sign OK on every ring.**" if t.sign_ok.all() else
                     "**CHECK: a ring reads with the wrong elevation sign -- see VBAP_ANALYSIS.md 4.2.**"))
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
# Truth checks: listed only for sessions whose logged angles and SourcePositionXYZ disagree (none
# expected in this run: the -20 ring is logged at el -20 in both).
rows = []
for name, s in summaries.items():
    for sess, t in (s.get("truth_check") or {}).items():
        rows.append({"condition": name, "session": sess, "scored_against": t["truth_from"],
                     **{f"miss_vs_{k}": v for k, v in t["median_miss_by_truth"].items()},
                     "verdict": t["verdict"],
                     "positions_flagged": [f"{p['position']} -> {p['best']}" for p in t["positions_flagged"]]})
display(pd.DataFrame(rows) if rows else Markdown("**No session needed a truth check.**"))
""")
code(r"""
# Trial alignment. n_on_sound should equal n_trials (720 per Sounds session, 120 per phoneme
# session and for the mount session), ambiguous False. label_shift_audit is an independent check
# from the DOAs: within-position scatter and a mount-free rigid-fit residual must be smallest at
# shift 0.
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

Mount-corrected angular miss (median °) over calibration-consistent, reliable trials. The `mono`
column is the mount session (pink noise, el 0 only) scored with the mount fitted on itself, so it
is in-sample; the mono rings to compare with are the Dec 3 ones (section 4).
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
use["el"] = np.round(use.truth_el) + 0.0
order = _st.stim_order(sorted(use.stim_label.unique()))

display(Markdown("**Median corrected miss by sound** (columns: group, render)"))
t = use.pivot_table(index="stim_label", columns=["group", "render"], values="miss_corrected",
                    aggfunc="median").round(1)
display(t.reindex([s for s in order if s in t.index]))
display(use.pivot_table(index="stim_label", columns=["group", "render"], values="miss_corrected",
                        aggfunc="size").reindex([s for s in order if s in t.index]))

sub = use[use.render == "vbap"]
if len(sub):
    display(Markdown("**VBAP** — median corrected miss by sound and ring elevation"))
    p = sub.pivot_table(index="stim_label", columns="el", values="miss_corrected", aggfunc="median").round(1)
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
## 4. VBAP vs mono comparisons (mono = Dec 3, read only)

Matched (azimuth, elevation) cells, per-sound deltas with bootstrap 95% CIs;
delta = VBAP − mono (positive = virtualization hurts). The mono side is the Dec 3 run
(`ref_*`, its own 36-position mount); the VBAP side uses the Dec 12 mount from the 0° ring.
`mono_el0_pink_dec12_vs_dec03` compares the two days' physical el-0 pink noise: a delta near 0
says the days measure alike (the Dec 12 side is in-sample, so it reads slightly better).
Written to `...\Objective_localization_rings_post_treatment_VBAP_output\results\comparisons`.
""")
code(r"""
comparisons = cc.run_all(registry, force=True)        # cheap: recomputed from all_trials.csv
if not comparisons:
    display(Markdown("**No comparison** -- the Dec 3 reference results were not found (section 0)."))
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
## 6. All sounds — VBAP (Dec 12-13) vs mono (Dec 3), inner rings

`compare_all_sounds_vbap.py`: the six 200 ms sounds and the phonemes together, one row per
sound, on the 36 matched ring directions. Positive delta = VBAP localizes worse.
""")
code(r"""
import compare_all_sounds_vbap as cas
allc = cas.main(conditions_file=CONDITIONS_FILE)
if not allc:
    display(Markdown("**Nothing to compare** (Dec 3 mono results not found)."))
for group, comp in allc.items():
    display(Markdown(f"### {group}: mono vs VBAP ({comp['n_shared_cells']} matched directions)"))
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
## 7. Alignment check (same table as `python check_alignment.py --conditions-file conditions_post_treatment_vbap.json`)

Every session should show all trials on sound (720/720 Sounds sessions, 120/120 phoneme sessions
and the mount session), `ambig` False, and no `EXCLUDED` / `CHECK` flag.
""")
code(r"""
import check_alignment
check_alignment.report_current(CONDITIONS_FILE)
""")

out = EXP_DIR / "pipeline_post_treatment_vbap.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(C), "cells")
