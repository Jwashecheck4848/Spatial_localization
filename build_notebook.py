"""Generate the canonical pipeline notebook (pipeline.ipynb) — a thin wrapper over the scripts.

Run `python build_notebook.py` to regenerate the notebook from this single source of truth.

The notebook drives every enabled condition in conditions.json through run_analysis.run()
(authoritative stimulus labels from stimuli.json, pink-noise mount calibration, per-condition
output dirs), then the cross-condition comparisons via compare_conditions.run_all().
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
# CAVE speaker-array validation — unified Zylia pipeline

> **Branch `rings-analysis-d-drive`** -- analyses `Objective_localization_rings` (2026-11): rings of
> speakers at el −20, 0 and +20 (12 azimuths each, 30° apart) and the 24 **outer** speakers that
> render the VBAP phantoms. Data: `D:\Audio_Localization_Jordan\Objective_localization_rings`
> (local copy); output: `D:\Audio_Localization_Jordan\Objective_localization_rings_output`. Both are
> set in `conditions.json`; `python check_paths.py` confirms them before a run.
> What changed from `newdata-fix` and what to check: `RINGS_ANALYSIS.md`.

One notebook, every condition. The **Zylia ZM-1** measures direction-of-arrival (rigid-sphere
first-order Ambisonic active intensity) for each recorded session. Conditions
(`conditions.json`), each physical (mono) and VBAP:

| group | conditions | sessions pooled | positions |
|---|---|---|---|
| **inner** (rings) | `pn_ring_*`, `fphon_ring_*`, `newstim_ring_*` | the el −20, 0 and +20 sessions of each sound | 12 az × 3 el |
| **outer** | `pn_outer_*`, `fphon_outer_*`, `newstim_outer_*` | one outer session per sound (`*_outer_mono` / `*VBAP180`) | 24 outer speakers (mono); 24 phantoms rotated 180° in azimuth (VBAP180) |

`pn` = pink noise, `fphon` = female phonemes, `newstim` = 250/1000/4000 Hz tones, phone ringing
and applause (each reported separately). Inner and outer are never pooled. One Zylia mount is
fitted on the mono ring pink noise (`pn_ring_mono`) and applied unchanged to every other
condition and sound, so VBAP error is rendering error.

Stimulus identity comes from the clip log and `stimuli.json`, never from audio inference.
Everything is cached — **Run All** again after an interruption, or flip `FORCE` to recompute
from the WAVs.
""")

md("## 0. Setup + CONFIG")
code(r"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display

EXP_DIR = Path.cwd()                      # the zylia_analysis/ folder (where this notebook lives)
sys.path.insert(0, str(EXP_DIR))
import run_analysis as ra
import compare_conditions as cc

# ---- CONFIG: all knobs in one place ----
FORCE              = False                 # master switch: recompute everything from the WAVs
SHOW_FIGURES       = True
ONLY               = None                  # substring filter for smoke tests (e.g. "Subject_30,25")
ra.RELIABLE_SNR_DB = 6.0                   # min in-band SNR (dB) for a trial's DOA to count
ra.MAX_RELIABLE_HZ = 5000.0                # tones at/above this are excluded (Hz). 4000 Hz passes;
                                           # set 2000 to drop it (kr~3.6: aliasing, not accuracy)

registry = json.loads((EXP_DIR / "conditions.json").read_text())
CONDITIONS_TO_RUN = [name for name, c in registry["conditions"].items() if c.get("enabled", True)]
print("enabled conditions :", CONDITIONS_TO_RUN)
print("comparisons        :", [c["name"] for c in registry["comparisons"]])
""")

md(r"""
### Stimuli (authoritative)

The block→sound map comes from the Unity `TrialDefGenerator` playlist (`stimuli.json`), not
from audio classification, so phone ringing / applause / speech keep their semantic identity in
every condition.
""")
code(r"""
stims = json.loads((EXP_DIR / "stimuli.json").read_text())
display(pd.DataFrame([{"stim_index": int(k), "label": v["label"], "type": v["type"],
                       "dominant_hz": v["dominant_hz"]}
                      for k, v in stims.items() if k.isdigit()]).set_index("stim_index"))
""")

md(r"""
### How a direction is computed from the Zylia recording

Every number downstream comes from one estimator (`zyldoa/doa.py`; full derivation in
`METHODS_zylia_doa.md`). Per trial:

1. **Isolate the trial** (`onsets.align_schedule`). One global clock fit (scale + offset)
   maps the clip log's ClipStart times onto the recording, checked against the energy
   envelope and, where energy alone is ambiguous, against the DOAs themselves (a one-trial
   shift puts a trial from the neighbouring speaker into each position). The analysis window
   is each trial's own logged clip: 20 ms after ClipStart to 20 ms before ClipEnd. Trials
   whose windows leave the recording are flagged `truncated` and excluded.
2. **STFT** the 19 capsule signals (2048-sample frames, 50% overlap).
3. **Encode to first-order ambisonics.** Project the 19 pressures onto real spherical
   harmonics (ACN/N3D) to get $[W, X, Y, Z](f)$ — an omni channel plus three orthogonal
   dipoles.
4. **Undo the rigid sphere.** The ZM-1 body filters each order with a frequency-dependent
   *mode strength* $b_n(kr)$ (second-kind spherical Hankel functions, $r=4.9$ cm); dividing
   it out (Tikhonov-regularized) restores the free-field relationship between $W$ and the
   dipoles. `tests/test_doa.py` verifies the whole chain recovers synthetic plane waves to
   $<1°$.
5. **Active intensity → direction.** $\mathbf{I} = \sum_f \mathrm{Re}\{W^*(f)\,[X,Y,Z](f)\}$
   over the analysis band points along net acoustic energy flow; azimuth =
   $\mathrm{atan2}(I_y, I_x)$, elevation = $\arcsin(I_z/\lVert\mathbf{I}\rVert)$.
6. **Band choice is physics, not preference.** First-order encoding is valid up to
   $kr \approx 1$ (≈1.1 kHz for this array). Broadband sounds use 400–1200 Hz; tones use
   ±1/6 octave around their frequency. The 4000 Hz tone ($kr \approx 3.6$) is far past the
   first-order limit: it is reported for the mono vs VBAP comparison, but its miss reflects
   spatial aliasing, not localization accuracy (`MAX_RELIABLE_HZ` drops it if set to 2000). Trials with in-band SNR < 6 dB are dropped (`reliable = False`).
7. **Mount calibration → miss.** The Zylia's orientation in the room is fit *per condition
   from pink-noise trials only* — either a constant azimuth offset + handedness, or a full
   rigid rotation (Procrustes), chosen automatically (`mount_model: auto`). Positions
   inconsistent with one mount are flagged outliers (`in_calibration = False`). The
   **corrected miss** is the great-circle angle between the mount-corrected DOA and the true
   direction. **Within-position precision** (median scatter of repeats about their own
   median direction) is calibration-free: sub-degree precision with a large miss means a
   *systematic, repeatable* bias — the tones' signature — not measurement noise.

### Is the DOA running on true signal? (raw-signal integrity)

Before any direction estimate, every session passes three checks the SNR gate cannot do
(`zyldoa/quality.py`): **capsule health** (per-capsule RMS and coherence against the robust
array median — a hot or dead capsule silently corrupts the SH encoding while total power
stays high), **clipping**, and **stimulus verification** (the measured average spectrum of
each stimulus group must match its authoritative label — catches wrong playback, not just
wrong bookkeeping). Capsules flagged *hot* or *dead* are **excluded from the encoding for
that session** — the remaining capsules still resolve first order — and every exclusion is
recorded in `summary.json`. This caught a real fault: capsule 16 emitted ~45 dB of garbage
through five July-9 CAVE sessions (az 0–60, el −25); excluding it recovers those cells from
~60° miss to the normal ~5°.

As an estimator-independence check, `doa.srp_doa` provides a second, independent DOA method:
an SH-domain steered-response-power scan (orders 0–3, valid to ~3.3 kHz) with optional
PHAT-style per-bin whitening — the classic SRP-PHAT reverberation trick, done in the SH
domain because the rigid sphere breaks free-field pairwise TDOAs. Section 2 cross-checks it
against the intensity estimator on sampled trials.
""")

md(r"""
## 1. Run all conditions

Each condition runs through the same engine into its own `results\<name>\` + `figures\<name>\`
under `Objective_localization_rings_output`. Externally-calibrated conditions automatically run
after their mount source (`pn_ring_mono`). The first full pass reads 56 sessions of 1-3 GB from
`D:\Audio_Localization_Jordan\Objective_localization_rings` (hours); every session is cached as it
finishes, and re-runs take minutes.
""")
code(r"""
def _cal_order(names):
    reg = registry["conditions"]
    return sorted(names, key=lambda n: reg[n].get("calibration", {}).get("mode") == "external")

summaries = {}
for name in _cal_order(CONDITIONS_TO_RUN):
    print("=" * 74); print("CONDITION:", name)
    kwargs = ra.load_condition(name)
    cond_only = kwargs.pop("only", None)
    if ONLY and cond_only:
        only = (cond_only if isinstance(cond_only, list) else [cond_only]) + [ONLY]
    else:
        only = ONLY or cond_only
    summaries[name] = ra.run(force=FORCE, figures=SHOW_FIGURES, only=only,
                             exclude=kwargs.pop("exclude", None), **kwargs)

frames = []
for name in summaries:
    d = pd.read_csv(ra.load_condition(name)["results_dir"] / "all_trials.csv")
    d.insert(0, "condition", name)
    frames.append(d)
trials = pd.concat(frames, ignore_index=True)
print(len(trials), "trials across", trials.condition.nunique(), "conditions")
""")

md(r"""
## 2. Per-condition QC

Inventory, the fitted mic mount (rigid rotation, from `pn_ring_mono`) and its per-day
stability, the truth-source and mount-consistency checks, trial alignment, an independent
estimator cross-check, and one onset/spectrogram figure per condition.
""")
code(r"""
GROUP = {n: registry["conditions"][n].get("group", "") for n in summaries}
RENDER = {n: ("vbap" if registry["conditions"][n].get("render") == "vbap" else "mono") for n in summaries}
trials["group"] = trials.condition.map(GROUP); trials["render"] = trials.condition.map(RENDER)
inv = (trials.groupby(["group", "render", "condition"])
       .agg(sessions=("folder", "nunique"), positions=("position", "nunique"),
            n_trials=("trial", "size"), n_reliable=("reliable", "sum"),
            n_elevations=("truth_el", lambda e: len(set(np.round(e).astype(int)))))
       .reset_index())
display(inv)
""")
code(r"""
for name, s in summaries.items():
    sel = s.get("mount_model_selection") or {}
    display(Markdown(
        f"**{name}** — {s['mounting_description']}  \n"
        f"mount model: `{sel.get('model', 'offset')}` ({sel.get('reason', '')})  \n"
        f"calibration outliers: {s['calibration_outlier_positions'] or 'none'}"))
    if s.get("mounting_by_day"):
        d = s["mounting_by_day"]
        display(pd.DataFrame(d["by_group"]).T)
        display(Markdown(f"az-offset spread {d['az_offset_spread_deg']}°, "
                         f"el-offset spread {d['el_offset_spread_deg']}° — {d['_caveat']}"))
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
# Truth source + mount checks.
# truth_check: the outer VBAP180 phantoms were rotated 180 deg in azimuth in Unity, but the
#   logged azimuth is the unrotated speaker direction, so those conditions are scored against
#   'logged_rot180' (azimuth + 180, same elevation). SourcePositionXYZ agrees except for the first
#   position (first trial for phonemes), logged unrotated. Each VBAP180 session is scored
#   against all three candidates; the verdict should read "OK: the audio follows
#   'logged_rot180'", and any position the audio places elsewhere is listed (e.g. if the first
#   position really played unrotated).
# mount_consistency_check: a mount fitted on the condition's own broadband positions vs the one
#   applied (from pn_ring_mono). For the PHYSICAL outer conditions it should be within a few
#   degrees (the Zylia was not touched); for VBAP it also absorbs rendering rotation.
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
# Trial-alignment QC (clip-log sessions). Every number downstream depends on each trial being
# matched to the right speaker position. `alignment_qc` comes from the global schedule aligner
# (onsets.align_schedule): n_on_sound should equal n_trials (120 per ring session, 240 per
# outer session) and shift_margin >= 1.
# `label_shift_audit` is an independent check from the DOAs themselves: within-position
# scatter and a mount-free rigid-fit residual must be smallest at shift 0. Any `suspect`
# session must be inspected (its *_onsets.png figure) before its numbers are used.
rows = []
for name, s in summaries.items():
    for sess, q in (s.get("alignment_qc") or {}).items():
        a = (s.get("label_shift_audit") or {}).get(sess, {})
        rows.append({"condition": name, "session": sess, "n_on_sound": q.get("n_on_sound"),
                     "n_trials": q.get("n_trials"), "shift_margin": q.get("shift_margin_trials"),
                     "ambiguous": q.get("ambiguous"), "audit_suspect": a.get("suspect"),
                     "scatter_by_shift": a.get("scatter_deg"),
                     "rigid_resid_by_shift": a.get("rigid_fit_resid_by_shift_deg")})
if rows:
    qc = pd.DataFrame(rows)
    display(qc)
    bad = qc[(qc.n_on_sound < 0.9 * qc.n_trials) | qc.ambiguous | qc.audit_suspect.fillna(False)]
    display(Markdown(f"**{len(bad)} session(s) need a look** (weak/ambiguous alignment or audit flag)"
                     if len(bad) else "**All sessions aligned cleanly.**"))
""")
code(r"""
# Estimator cross-check: SH-domain SRP(-PHAT) vs the production intensity estimator on a
# sample of reliable pink-noise trials per condition. Large systematic disagreement on
# healthy broadband trials would indicate an estimator artifact; agreement (within the
# grid/reverb noise of each method) means conclusions are not an artifact of one algorithm.
import numpy as np
from zyldoa import doa as _doa, pipeline as _pl, geometry as _geo
from zyldoa.wavio import open_recording as _open

N_TRIALS = 12
for name in summaries:
    kwargs = ra.load_condition(name)
    d = pd.read_csv(kwargs["results_dir"] / "all_trials.csv")
    d = d[d.reliable & d.in_calibration & (d.stim_label == "pink noise")]
    if not len(d):
        continue
    take = d.sample(min(N_TRIALS, len(d)), random_state=0)
    diffs = []
    for folder_name, grp in take.groupby("folder"):
        folder = kwargs["data_root"] / folder_name
        npz = np.load(kwargs["results_dir"] / f"{_pl.folder_tag(folder)}_align.npz")
        wav = _open(folder); sr = wav.sample_rate
        onset_of = dict(zip(npz["trial"].tolist(), npz["onset_samples"].tolist()))
        for _, row in grp.iterrows():
            w0 = float(row.win_start_s) if "win_start_s" in row and pd.notna(row.win_start_s) else 0.10
            w1 = float(row.win_end_s) if "win_end_s" in row and pd.notna(row.win_end_s) else 0.40
            seg = wav.read(int(onset_of[int(row.trial)]) + int(w0 * sr), int((w1 - w0) * sr))
            saz, sel = _doa.srp_doa(seg, sr, phat=True)
            a = _geo.azel_to_unit(row.doa_az, row.doa_el); b = _geo.azel_to_unit(saz, sel)
            diffs.append(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        wav.close()
    print(f"{name:>14}: median |SRP - intensity| = {np.median(diffs):5.1f} deg "
          f"(p90 {np.percentile(diffs, 90):5.1f}, n={len(diffs)})")
""")
code(r"""
# One representative onset/spectrogram QC figure per condition (all sessions are in figures/<name>/)
for name, s in summaries.items():
    figdir = ra.load_condition(name)["figures_dir"]
    tag0 = s["positions"][0]["tag"]
    for suffix in ("onsets", "spectrograms"):
        p = figdir / f"{tag0}_{suffix}.png"
        if p.exists():
            display(Markdown(f"**{name}** — `{tag0}` {suffix}")); display(Image(str(p)))
""")

md(r"""
## 3. Results — accuracy by stimulus and elevation

Mount-corrected angular miss (median °) over calibration-consistent trials.
""")
code(r"""
# Where the misses are: heatmap (az x el) + per-elevation arrow maps.
# Arrows run from each TRUE direction to the median MEASURED direction:
# tangential component = azimuth error, radial = elevation error (outward = heard too high).
# White heatmap cells = no calibration-consistent reliable trials there (outlier positions).
for name in summaries:
    for fname, sub in (("miss_map.png", "noise-like (pink noise + applause)"),
                       ("miss_map_tones.png", "tones (250 Hz + 1000 Hz; note the wider scale)")):
        # outer conditions: elevations grouped into 20-deg bands
        p = ra.load_condition(name)["figures_dir"] / fname
        if p.exists():
            display(Markdown(f"**{name}** — {sub}")); display(Image(str(p)))
""")
code(r"""
# Median corrected miss by SOUND: inner rings and outer speakers, mono vs VBAP side by side
rows = []
for name, s in summaries.items():
    for lab, v in s["corrected_miss_by_stimulus"].items():
        rows.append(dict(group=GROUP[name], render=RENDER[name], stimulus=lab,
                         median_miss_deg=v["median"], n=v["n"]))
by_stim = pd.DataFrame(rows)
display(by_stim.pivot_table(index="stimulus", columns=["group", "render"],
                            values="median_miss_deg", aggfunc="first"))
display(by_stim.pivot_table(index="stimulus", columns=["group", "render"], values="n", aggfunc="first"))

# By elevation. Inner: the three rings. Outer: 20-deg bands (the outer speakers sit at ~20
# different elevations between -22 and +62 deg).
use = trials[trials.reliable & trials.in_calibration].copy()
use["el"] = np.where(use.group == "outer", 20 * np.round(use.truth_el / 20), np.round(use.truth_el)) + 0.0
for g in ("inner", "outer"):
    sub = use[use.group == g]
    if len(sub):
        display(Markdown(f"**{g}** — median corrected miss by "
                         f"{'ring elevation' if g == 'inner' else '20-deg elevation band (centre)'}"))
        display(sub.pivot_table(index=["stim_label", "el"], columns="render",
                                values="miss_corrected", aggfunc="median").round(1))
""")
code(r"""
# Precision vs accuracy: sub-degree precision with a large miss = a systematic bias, not noise.
rows = []
for name, s in summaries.items():
    prec = s["within_position_precision_by_stimulus"]
    for lab, v in s["corrected_miss_by_stimulus"].items():
        rows.append(dict(condition=name, stimulus=lab,
                         miss_deg=v["median"], precision_deg=prec.get(lab)))
display(pd.DataFrame(rows).set_index(["stimulus", "condition"]).sort_index())
""")

md(r"""
## 4. Cross-condition comparisons

Matched (azimuth, elevation) cells only; per-stimulus deltas carry bootstrap 95% CIs.
One VBAP-vs-mono comparison per sound batch (pink noise, phonemes, the five 200 ms sounds) and
group (`inner_*` = rings pooled, matched directions; `outer_*` = outer speakers vs the VBAP180
phantoms, pooled because the phantoms sit 180° away in azimuth); delta = VBAP − mono, so
positive means virtualization hurts. Written to `D:\Audio_Localization_Jordan\Objective_localization_rings_output\results\comparisons`.
""")
code(r"""
comparisons = cc.run_all(registry, force=FORCE)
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
    p = ra.load_condition(name)["results_dir"] / "report.md"
    display(Markdown(f"--- \n# Condition: {name}"))
    display(Markdown(p.read_text(encoding="utf-8")))
""")

md(r"""
## 6. All sounds — physical (mono) vs VBAP, inner rings and outer speakers separately

`compare_all_sounds.py`: one comparison per group, broken down by sound (pink noise, phonemes,
250/1000/4000 Hz tones, phone ringing, applause). Positive delta = VBAP localizes worse.

* **inner** pools the three rings and compares mono and VBAP at the same 36 directions.
* **outer** compares the 24 outer speakers (mono) with the 24 VBAP180 phantoms, which sit 180°
  away in azimuth at the same elevations. No direction is shared, so each side is pooled over
  its own directions; the second figure shows each direction's miss against its elevation.
""")
code(r"""
import compare_all_sounds as cas
def _flat(comp):
    pooled = comp.get("matching") == "pooled"
    return pd.DataFrame([{"sound": lab, "mono_median_deg": v["mono"]["median"],
                          "vbap_median_deg": v["vbap"]["median"],
                          "delta_vbap_minus_mono": v["delta"]["delta"], "delta_ci95": v["delta"]["ci95"],
                          "significant": v["delta"]["significant"], "n_mono": v["mono"]["n"],
                          "n_vbap": v["vbap"]["n"],
                          ("directions_mono/vbap" if pooled else "matched_directions"):
                              (f"{v['n_directions_mono']}/{v['n_directions_vbap']}" if pooled
                               else v["n_matched_cells"])}
                         for lab, v in comp["per_stimulus"].items()]).set_index("sound")

for group, comp in cas.main().items():
    how = ("pooled over all directions (not direction-matched)" if comp.get("matching") == "pooled"
           else f"{comp['n_shared_cells']} matched directions")
    display(Markdown(f"### {group}: mono vs VBAP ({how})"))
    display(_flat(comp))
    for fig in comp.get("figures", []):
        if Path(fig).exists():
            display(Image(fig))
""")

md(r"""
## 7. Alignment check (same table as `python check_alignment.py`)

Every session should show all trials on sound (120/120 ring sessions, 240/240 outer sessions),
`ambig` False, and no `EXCLUDED` / `CHECK` flag. An EXCLUDED session needs a look at its `*_onsets.png` before it is accepted or given an
`alignment_shift_override` in `conditions.json`.
""")
code(r"""
import check_alignment
check_alignment.report_current()
""")

out = EXP_DIR / "pipeline.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(C), "cells")
