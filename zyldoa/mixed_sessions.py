"""Clip-log sessions that play several sounds in one recording (rings post-treatment, 2026-12).

`Objective_localization_rings_post_treatment` was recorded in two kinds of session per ring
(el -20, 0, +20; 12 speakers, 30 deg apart):

* `Sounds_<ring>_mono`: the six 200 ms sounds in ONE session. For each speaker in turn: 10 trials
  of pink noise, then 10 of the 250 Hz, 1000 Hz and 4000 Hz tones, applause and phone ringing
  (60 trials per speaker, 720 per session, one clip every 3.2 s, ~38.5 min).
* `female_phonemes_<ring>_mono`: the ten phonemes, 120 trials, as in the earlier rings data.

Zylia Studio exported each ~40 min `Sounds_*` take as two WAVs, `Take_X.wav` + `Take_X_1.wav`.
`wavio.open_recording` already reads such parts as one continuous recording; `split_qc` below
checks from the trial onsets themselves that nothing was lost or duplicated at the join.

`unity.parse_clip_log` and `pipeline.align_and_classify` (unchanged, still used for the earlier
recordings) assume ONE sound per session. Differences here:

* Stimulus per TRIAL, from that row's ClipName, not one family per session. (The old rule would
  also have read `Sounds_0_mono`, whose CSV is named `female_phonemes_0_mono___...csv`, as a
  phoneme session, and failed on `Sounds_minus20_mono`, whose names carry no sound at all.)
* Whole-trial alignment ambiguity is resolved from the per-block level signature
  (`onsets.align_schedule_env`), which assumes every trial of a block plays at the same level.
  With six sounds per speaker that only holds for a run of one sound at one speaker (10 trials),
  so those runs are the alignment blocks. Single-sound sessions keep the speaker index, exactly
  as before.
* DOA shift check: each trial is localized in its own sound's band (tones +/- 1/6 octave, noise
  400-1200 Hz) and grouped by the same sound-and-speaker runs (see `doa_shift_check` for why
  not by speaker). A one-trial relabelling misplaces at least one trial per change of speaker
  (11 per ring session, whatever its length), so the margin it needs is capped at half of that.
  For the 120- and 240-trial sessions this gives the same margin as before (3 and 7).
* Split recordings: `split_qc` reports, for each join between WAV parts, the step in trial
  onset timing at the join; a gap or overlap at the join would show up as a step of that size.
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

from . import onsets, stimid, doa, unity
from .pipeline import (CACHE_SCHEMA, OUTLIER_DEG, _family_band, clip_window,
                       complete_trials_mask, folder_tag)
from .wavio import MultiZyliaWav, open_recording

MIXED_SCHEMA = 2            # bump to invalidate the post-treatment stage-1 caches only
SPLIT_JUMP_WARN_MS = 10.0   # onset-timing jump across a WAV join above this = data missing/duplicated
SPLIT_WINDOW_TRIALS = 60    # on-sound trials on each side of a join used to measure the jump


def trial_family(clip_name: str) -> str | None:
    """Stimulus family of ONE trial from its ClipName ('01_pink_noise.wav', '250hz200ms.wav',
    'Ah.wav', ...); None when the name does not decode."""
    cn = (clip_name or "").strip()
    if not cn:
        return None
    if Path(cn).stem.lower() in unity.PHONEME_CLIPS:
        return "phonemes"
    try:
        return unity.clip_family(cn)
    except ValueError:
        return None


def _runs(keys) -> np.ndarray:
    """Run index of each element: consecutive equal keys share one id (0, 1, 2, ...)."""
    out, run, prev = [], -1, object()
    for k in keys:
        if k != prev:
            run += 1
            prev = k
        out.append(run)
    return np.asarray(out, dtype=int)


def parse_clip_log_mixed(folder: Path, verbose: bool = True) -> dict:
    """`unity.parse_clip_log` with the stimulus taken per trial from ClipName.

    Returns the same arrays (truth from SourcePositionAzimuth/Elevation/Distance, XYZ direction,
    SpeakerChannelIndex as `block`), plus:
      families     the session's families in playing order
      family       the single family, or 'mixed'
      align_block  alignment block per trial: runs of one sound at one speaker when the session
                   mixes sounds, else the speaker index (identical to the old behaviour)"""
    folder = Path(folder)
    path = unity.find_clip_log(folder)
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows in clip log: {path}")
    fams = [trial_family(r.get("ClipName")) for r in rows]
    if any(f is None for f in fams):
        # some ClipNames do not decode: fall back to one family for the whole session
        # (folder name first, then CSV name -- the old rule)
        fallback = unity.session_family(folder, path, rows, verbose=verbose)
        fams = [f or fallback for f in fams]
    order = list(dict.fromkeys(fams))
    mixed = len(order) > 1
    if verbose:
        named = {}
        for label, name in (("folder", folder.name), ("CSV", path.name)):
            try:
                named[label] = unity.clip_family(name)
            except ValueError:
                pass
        if mixed and named:
            print(f"  [note] {folder.name}: {len(order)} sounds in one session from ClipName "
                  f"({', '.join(order)}); ignoring the {' and '.join(named)} name, which "
                  f"suggests '{next(iter(named.values()))}'")
        elif not mixed and any(v != order[0] for v in named.values()):
            print(f"  [note] {folder.name}: sound '{order[0]}' (from ClipName); "
                  + ", ".join(f"the {k} name suggests '{v}'" for k, v in named.items()))
    block = np.array([int(r["SpeakerChannelIndex"]) for r in rows], dtype=int)
    stim_index = np.array([unity.FAMILY_STIM_INDEX[f] for f in fams], dtype=int)
    align_block = _runs(zip(block.tolist(), stim_index.tolist())) if mixed else block.copy()
    onset, clip_dur, t_az, t_el, t_r, x_az, x_el, x_r = ([] for _ in range(8))
    for r in rows:
        onset.append(float(r["ClipStart"]))
        try:
            clip_dur.append(float(r["ClipEnd"]) - float(r["ClipStart"]))
        except (KeyError, TypeError, ValueError):
            clip_dur.append(float("nan"))
        t_az.append(float(r["SourcePositionAzimuth"]) % 360.0)
        t_el.append(float(r["SourcePositionElevation"]))
        t_r.append(float(r["SourcePositionDistance"]) / 100.0)
        a, e, d = unity.xyz_to_azel(r.get("SourcePositionXYZ"))
        x_az.append(a); x_el.append(e); x_r.append(d)
    return {
        "trial": np.arange(len(rows), dtype=int),
        "block": block,
        "align_block": align_block,
        "onset_unity_s": np.array(onset, float),
        "clip_dur_s": np.array(clip_dur, float),
        "stim_index": stim_index,
        "truth_az": np.array(t_az, float),
        "truth_el": np.array(t_el, float),
        "truth_r": np.array(t_r, float),
        "family": "mixed" if mixed else order[0],
        "families": order,
        "source_type": "+".join(sorted({(r.get("SourceType") or "").strip() for r in rows})),
        "speaker_channel": np.array([unity._int_or(r.get("SpeakerChannel"), -1) for r in rows], int),
        "xyz_az": np.array(x_az, float),
        "xyz_el": np.array(x_el, float),
        "xyz_r": np.array(x_r, float),
        "csv_name": path.name,
    }


def doa_shift_check(wav, group_blocks: np.ndarray, pos_blocks: np.ndarray, bands: list, win,
                    max_shift: int = 3):
    """`pipeline._doa_shift_check` for sessions mixing sounds.

    Each trial is localized in its own sound's band (`bands[i]`) and grouped by `group_blocks`:
    runs of one sound at one speaker (the alignment blocks). Grouping a whole speaker's six
    sounds together does not work: each tone has its own repeatable bias (e.g. the 1000 Hz tone
    sits 10-22 deg from the noise sounds at some speakers, right at the 15 deg outlier line), so
    ten trials at a time flip between outlier and inlier depending on which trial is the group's
    centre, and that swamps the one trial per speaker change that a shift moves. Within one
    sound at one speaker the ten trials agree to ~1 deg. The outlier margin a shift must lose by
    is capped at half the number of speaker changes (`pos_blocks`; see module docstring)."""
    sr = wav.sample_rate
    group_blocks = np.asarray(group_blocks)
    pos_blocks = np.asarray(pos_blocks)
    runs = [len(list(g)) for _, g in itertools.groupby(group_blocks.tolist())]
    run_len = int(np.median(runs)) if runs else 10
    max_shift = int(max(1, min(max_shift, (run_len - 1) // 2)))
    n_changes = max(1, len([1 for _ in itertools.groupby(pos_blocks.tolist())]) - 1)

    def check(onset_s, on_sound):
        n = len(onset_s)
        U = np.full((n, 3), np.nan)
        for i in np.flatnonzero(on_sound):
            seg = wav.read(int(round((onset_s[i] + win[0]) * sr)), int((win[1] - win[0]) * sr))
            if len(seg) < 256:
                continue
            I = doa.intensity_vector(seg, sr, bands[i])
            nrm = np.linalg.norm(I)
            if nrm > 0:
                U[i] = I / nrm
        has = np.isfinite(U[:, 0])
        n_has = int(has.sum())
        sc, outl, equiv = {}, {}, {}
        for k in range(-max_shift, max_shift + 1):
            groups: dict = {}
            same = []
            for i in range(n):
                j = i + k
                if 0 <= j < n and has[i]:
                    groups.setdefault(int(group_blocks[j]), []).append(U[i])
                    same.append(group_blocks[j] == group_blocks[i])
            dev, n_out = [], 0
            for g in groups.values():
                if len(g) < 3:
                    continue
                g = np.array(g)
                A = np.degrees(np.arccos(np.clip(g @ g.T, -1, 1)))
                d = A[int(np.argmin(np.median(A, axis=1)))]
                dev += list(d); n_out += int((d > OUTLIER_DEG).sum())
            sc[k] = float(np.mean(dev)) if dev else None
            outl[k] = n_out if dev else None
            equiv[k] = bool(same) and float(np.mean(same)) >= 0.99
        valid = [k for k in sc if sc[k] is not None]
        if 0 not in valid:
            return {"best_shift": None, "decisive": False, "scatter_deg": {}, "outliers": {}}
        best = min(valid, key=lambda k: (outl[k], sc[k]))
        if equiv.get(best) and best != 0:
            best = 0
        others = [k for k in valid if k != best and not (equiv.get(k) and equiv.get(best))]
        margin = max(3, min(int(0.03 * n_has), n_changes // 2))
        need = outl[best] + margin
        decisive = (not others) or all(outl[k] >= need for k in others)
        return {"best_shift": int(best), "decisive": bool(decisive), "n_trials_used": n_has,
                "margin_needed": int(margin),
                "outliers": {str(k): outl[k] for k in valid},
                "scatter_deg": {str(k): round(sc[k], 2) for k in valid},
                "equivalent_shifts": [int(k) for k, e in equiv.items() if e and k != 0]}
    return check


def _step_at(t, y, after):
    """Robust fit y = a + b*t + step*after; returns step (same units as y)."""
    X = np.column_stack([np.ones_like(t), t - t.mean(), after.astype(float)])
    keep = np.ones(len(t), bool)
    coef = np.zeros(3)
    for _ in range(4):
        if keep.sum() < 4 or not after[keep].any() or after[keep].all():
            return None
        coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        r = y - X @ coef
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r) <= max(5 * mad, 0.003)
        if (new == keep).all():
            break
        keep = new
    return float(coef[2])


def split_qc(wav, unity_onsets: np.ndarray, onset_s: np.ndarray, on_sound: np.ndarray,
             scale: float | None = None) -> dict | None:
    """For a recording exported as several WAV parts: does the trial timing run straight through
    each join? Unity's schedule maps onto the audio by one straight clock line, so around a join
    the detected onsets of the SPLIT_WINDOW_TRIALS on-sound trials on each side are fitted with
    one line (common clock rate) plus a step at the join (robust least squares). The step is
    the jump: 0 = the parts are contiguous; audio missing at the join gives a negative step of
    that size, audio repeated a positive one (and, if larger than ~60 ms, trials after the join
    off sound). The clock line is fitted here rather than taken from the aligner (`scale` is
    ignored), so a slightly mis-estimated clock rate cannot pose as a jump."""
    if not isinstance(wav, MultiZyliaWav):
        return None
    sr = wav.sample_rate
    starts = [int(s) for s in wav._starts]
    parts = [{"file": p.path.name, "duration_s": round(p.n_frames / sr, 2)} for p in wav.parts]
    u = np.asarray(unity_onsets, float)
    on = np.asarray(onset_s, float)
    out = []
    for b in starts[1:-1]:
        t = b / sr
        before = np.flatnonzero(on < t)
        after = np.flatnonzero(on >= t)
        rb = [i for i in before if on_sound[i]][-SPLIT_WINDOW_TRIALS:]
        ra = [i for i in after if on_sound[i]][:SPLIT_WINDOW_TRIALS]
        jump = None
        if len(rb) >= 3 and len(ra) >= 3:
            idx = np.array(rb + ra)
            step = _step_at(u[idx], on[idx], np.isin(idx, ra))
            jump = None if step is None else step * 1000.0
        n_after = len(after)
        frac_after = float(np.mean(on_sound[after])) if n_after else None
        ok = (jump is not None and abs(jump) <= SPLIT_JUMP_WARN_MS
              and (frac_after is None or frac_after >= 0.9))
        out.append({"join_s": round(t, 2), "trials_before": int(len(before)),
                    "trials_after": int(n_after),
                    "jump_ms": None if jump is None else round(jump, 2),
                    "on_sound_after": None if frac_after is None else round(frac_after, 3),
                    "ok": bool(ok)})
    return {"parts": parts, "joins": out, "ok": all(j["ok"] for j in out)}


def align_and_classify(folder: Path, results_dir: Path, force: bool = False,
                       user_shift: int | None = None) -> dict:
    """Stage 1 for the post-treatment sessions: separate trials and record each one's sound.

    Same outputs and cache files as `pipeline.align_and_classify` (so `pipeline.estimate_doa`,
    the quality checks and the figures read them unchanged), with per-trial stimuli,
    sound-and-speaker alignment blocks, the per-band DOA shift check and the split-WAV check."""
    folder = Path(folder)
    results_dir = Path(results_dir)
    tag = folder_tag(folder)
    npz_path = results_dir / f"{tag}_align.npz"
    meta_path = results_dir / f"{tag}_align.json"
    if npz_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if (meta.get("schema") == CACHE_SCHEMA and meta.get("mixed_schema") == MIXED_SCHEMA
                and meta.get("user_shift") == user_shift):
            meta["npz_path"] = str(npz_path)
            return meta

    log = parse_clip_log_mixed(folder)
    blocks, align_blocks, stim_index = log["block"], log["align_block"], log["stim_index"]
    wav = open_recording(folder)
    st = log["source_type"].lower(); nm = folder.name.lower()
    if ("vbap" in nm and "vbp" not in st) or ("mono" in nm and "mono" not in st):
        print(f"  [warn] {folder.name}: folder name and clip-log SourceType "
              f"({log['source_type']}) disagree -- check which render this session really is")
    dur_ok = log["clip_dur_s"][np.isfinite(log["clip_dur_s"])]
    min_dur = float(np.min(dur_ok)) if len(dur_ok) else 0.2
    fam_of = {v: k for k, v in unity.FAMILY_STIM_INDEX.items()}
    bands = [_family_band(fam_of[int(s)]) for s in stim_index]
    check = doa_shift_check(wav, align_blocks, blocks, bands, clip_window(min_dur))
    al = onsets.align_schedule(wav, log["onset_unity_s"], align_blocks,
                               clip_dur_s=log["clip_dur_s"], doa_check=check,
                               user_shift=user_shift)
    osamp = al["onset_samples"]
    complete = complete_trials_mask(osamp, wav.sample_rate, wav.n_frames)
    if not complete.all():
        print(f"  [warn] {folder.name}: {int((~complete).sum())} trial(s) truncated "
              f"(recording ends at {wav.duration_s:.1f} s, last onset at "
              f"{osamp.max() / wav.sample_rate:.1f} s)")
    if not complete.any():
        raise ValueError(f"{folder.name}: no complete trials inside the recording")
    sq = split_qc(wav, log["onset_unity_s"], al["onset_s"], al["on_sound"])
    if sq is not None:
        for j in sq["joins"]:
            frac = "n/a" if j["on_sound_after"] is None else f"{j['on_sound_after']:.0%}"
            print(f"  [split] {folder.name}: WAV parts join at {j['join_s']} s; onset timing "
                  f"jumps {j['jump_ms']} ms across the join, {frac} of the "
                  f"{j['trials_after']} trials after it on sound -> "
                  f"{'OK (contiguous)' if j['ok'] else 'CHECK: audio missing or repeated at the join'}")
        al["alignment_qc"]["split_ok"] = sq["ok"]
    spec_win = clip_window(min_dur)
    ident = stimid.identify_blocks(wav, osamp[complete], stim_index[complete], win=spec_win)
    wav.close()

    fam_n = {f: int(np.sum(stim_index == unity.FAMILY_STIM_INDEX[f])) for f in log["families"]}
    meta = {
        "schema": CACHE_SCHEMA, "mixed_schema": MIXED_SCHEMA,
        "folder": folder.name, "tag": tag, "csv_name": log["csv_name"],
        "ground_truth": {"packed": True, "azimuth_deg": None, "azimuth_range_deg": None,
                         "elevation_deg": None, "radius_m": None, "family": log["family"]},
        "families": log["families"], "trials_per_family": fam_n,
        "n_trials": int(len(blocks)), "n_truncated": int((~complete).sum()),
        "n_bursts_detected": al["n_bursts_detected"],
        "n_alignment_blocks": int(len(np.unique(align_blocks))),
        "block_offsets": al["block_offsets"], "block_offset_confidence": al["block_offset_confidence"],
        "block_repaired": al["block_repaired"],
        "block_info": {int(b): ident[b]["info"] for b in ident},
        "has_trial_truth": bool(np.isfinite(log["truth_az"]).any()),
        "source_type": log["source_type"],
        "alignment_qc": al["alignment_qc"],
        "split_qc": sq,
        "user_shift": user_shift,
        "npz_path": str(npz_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        npz_path, env=al["env"], env_rate=al["env_rate"], onset_samples=osamp,
        onset_s=al["onset_s"], bursts_s=al["bursts_s"], blocks=blocks, align_blocks=align_blocks,
        trial=log["trial"], stim_index=stim_index, truth_az=log["truth_az"],
        truth_el=log["truth_el"], truth_r=log["truth_r"], clip_dur_s=log["clip_dur_s"],
        on_sound=al["on_sound"], contrast_db=al["contrast_db"],
        speaker_channel=log["speaker_channel"],
        block_freqs=ident[next(iter(ident))]["freqs"],
        block_psd=np.array([ident[b]["psd"] for b in sorted(ident)]),
        block_ids=np.array(sorted(ident)),
    )
    return meta


def split_figure(folder_name: str, npz, split: dict, out_path: Path) -> None:
    """Envelope +/- 12 s around each WAV join with the trial onsets marked: the onset markers
    should sit on the bursts on both sides of the dashed join line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    joins = split.get("joins") or []
    if not joins:
        return
    env = npz["env"]; rate = float(npz["env_rate"]); on = npz["onset_s"]
    tt = np.arange(len(env)) / rate
    edb = 20 * np.log10(env + 1e-9)
    fig, axs = plt.subplots(len(joins), 1, figsize=(14, 2.8 * len(joins)), squeeze=False)
    for ax, j in zip(axs[:, 0], joins):
        lo, hi = j["join_s"] - 12, j["join_s"] + 12
        m = (tt >= lo) & (tt <= hi)
        ax.plot(tt[m], edb[m], lw=0.5, color="#5B7FA5")
        for s in on[(on >= lo) & (on <= hi)]:
            ax.axvline(s, color="#E8873C", lw=0.8, alpha=0.8)
        ax.axvline(j["join_s"], color="k", ls="--", lw=1.2)
        ax.set_xlim(lo, hi); ax.set_xlabel("time in the joined recording (s)")
        ax.set_ylabel("env (dB)")
        ax.set_title(f"join at {j['join_s']} s: onset jump {j['jump_ms']} ms -> "
                     f"{'OK' if j['ok'] else 'CHECK'}", fontsize=9)
    fig.suptitle(f"{folder_name} - WAV parts joined (dashed = join, orange = trial onset)", y=1.0)
    fig.tight_layout(); fig.savefig(out_path, dpi=110, bbox_inches="tight"); plt.close(fig)
