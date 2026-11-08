"""Parse the Unity experiment logs for per-trial timing, stimulus identity, and truth.

The current (2026-09) format is a single comma-delimited clip-log CSV per session folder, one
row per trial (columns: SourceType, SpeakerChannelIndex, SpeakerChannel, SourcePositionXYZ,
SourcePositionAzimuth, SourcePositionElevation, SourcePositionDistance, ClipNumber,
ClipRepetition, ClipName, DateTime, ClipStart, ClipEnd). One session always sweeps every
speaker position for a single stimulus family (pink noise OR phonemes, never mixed in one
file); per-trial truth position and clip timing both live directly on each row, so no
separate frame-by-frame log or per-trial join is needed (`parse_clip_log`). Legacy
ground-truth sessions (single fixed physical position, folder name `Subject_<az>,<el>,<r>`)
are still identified by `parse_ground_truth`, used only for those folders' dedup key.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np


def parse_ground_truth(folder_name: str) -> dict:
    """Parse the session position from a LEGACY folder name (single fixed physical speaker).

    'Subject_15,0,1.63_AVLoc_Data_...'      -> single position {azimuth, elevation, radius}.
    'Subject_0-345,25,1.63,V_AVLoc_Data...' -> packed session (one recording sweeps an azimuth
    range at a fixed elevation): azimuth_deg is None (per-trial truth came from the retired
    TrialData CSV in that era). New clip-log sessions carry no position in the folder name at
    all -- see `parse_clip_log`, which supplies fully per-trial truth instead."""
    m = re.search(r"Subject_(\d+\.?\d*)-(\d+\.?\d*),(-?\d+\.?\d*),(-?\d+\.?\d*)", folder_name)
    if m:
        a0, a1, el, r = (float(x) for x in m.groups())
        return {"packed": True, "azimuth_deg": None, "azimuth_range_deg": [a0, a1],
                "elevation_deg": el, "radius_m": r}
    m = re.search(r"Subject_(-?\d+\.?\d*),(-?\d+\.?\d*),(-?\d+\.?\d*)", folder_name)
    if not m:
        raise ValueError(f"Cannot parse position from folder: {folder_name}")
    az, el, r = (float(x) for x in m.groups())
    return {"packed": False, "azimuth_deg": az, "elevation_deg": el, "radius_m": r}


# Trailing session timestamp on every new-format folder/file name, e.g.
# '..._2026__09_14__18_22_17'. Stripping it yields the retake-identity used for dedup: two
# takes of the same stimulus/speaker-setup/VBAP/curtain combination share this key, and
# 'duplicates: latest' (run_analysis.discover_sessions) keeps the newer one.
_TIMESTAMP_SUFFIX_RE = re.compile(r"_*\d{4}__\d{2}_\d{2}__\d{2}_\d{2}_\d{2}_*$")


def session_key(folder_name: str) -> str:
    """Retake-identity key for a new-format clip-log session: the folder name with its
    trailing timestamp (and any surrounding underscores) stripped."""
    return _TIMESTAMP_SUFFIX_RE.sub("", folder_name)


# Stimulus family is constant for an entire clip-log session (`session_family`): from the
# ClipName column when it decodes ('01_pink_noise.wav', '250hz200ms.wav', the ten phoneme
# files), else from the folder name, else from the CSV filename. ClipNumber is reused (0-9)
# with a different meaning in each family, so it cannot identify the family on its own.
# Families added 2026-10-03: 250/1000/5000 Hz tones, phone ringing, applause; the 2026-11
# rings recordings use a 4000 Hz tone instead of the 5000 Hz one.
FAMILY_STIM_INDEX = {
    "pink noise": 0,
    "phonemes": 1,
    "250 hz tone": 2,
    "1000 hz tone": 3,
    "5000 hz tone": 4,
    "phone ringing": 5,
    "applause": 6,
    "4000 hz tone": 7,      # rings recordings (2026-11): replaces the 5000 Hz tone
}

# The ten phoneme clips (female and male sets share these file names). A session whose
# ClipNames are all in this set is a phoneme session, whatever its CSV/folder is called.
PHONEME_CLIPS = {"ah", "ba", "fa", "ka", "la", "ma", "pa", "ra", "sa", "za"}


def clip_family(csv_name: str) -> str:
    """Stimulus family from a clip-log CSV's filename.

    Order matters: 'phoneme' must be checked before 'phone' (it's a substring of it), and the
    specific new-sound tokens before the generic 'pink'/'noise' fallback."""
    n = csv_name.lower()
    if "phoneme" in n:
        return "phonemes"
    if "250hz" in n:
        return "250 hz tone"
    if "1000hz" in n:
        return "1000 hz tone"
    if "4000hz" in n:
        return "4000 hz tone"
    if "5000hz" in n:
        return "5000 hz tone"
    if "applause" in n:
        return "applause"
    if "phone" in n:
        return "phone ringing"
    if "pink" in n or "noise" in n:
        return "pink noise"
    raise ValueError(f"Cannot determine stimulus family from CSV filename: {csv_name}")


def _int_or(x, default: int) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def find_clip_log(folder: Path) -> Path:
    """The session's single clip-log CSV (exactly one per folder in the new format)."""
    hits = sorted(h for h in Path(folder).glob("*.csv") if not h.name.startswith("."))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one clip-log CSV in {folder}, found {len(hits)}: "
            f"{[h.name for h in hits]}")
    return hits[0]


def parse_clip_log(folder: Path, verbose: bool = True) -> dict:
    """Parse the session's single clip-log CSV into the arrays `align_and_classify` needs.

    One row = one trial. `SpeakerChannelIndex` groups trials by speaker position and is used
    directly as the clock-alignment block id (trials for one position are recorded back to
    back, exactly like the legacy per-block clock assumption). `stim_index` is constant for
    the whole session (its stimulus family, `session_family`). Truth position comes
    straight from `SourcePositionAzimuth/Elevation/Distance`: azimuth is normalized to 0-360
    deg clockwise (source files use either that convention directly, or a signed -180..+180
    convention -- `% 360.0` reconciles both since they share the same rotational sense);
    elevation is already referenced to listener ear height; distance is in CENTIMETRES and is
    converted to metres."""
    path = find_clip_log(folder)
    rows = []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows in clip log: {path}")
    family = session_family(folder, path, rows, verbose=verbose)
    stim_index_val = FAMILY_STIM_INDEX[family]
    trial, block, onset_s, clip_dur, truth_az, truth_el, truth_r = [], [], [], [], [], [], []
    xyz_az, xyz_el, xyz_r = [], [], []
    for i, row in enumerate(rows):
        trial.append(i)
        block.append(int(row["SpeakerChannelIndex"]))
        onset_s.append(float(row["ClipStart"]))
        try:
            clip_dur.append(float(row["ClipEnd"]) - float(row["ClipStart"]))
        except (KeyError, TypeError, ValueError):
            clip_dur.append(float("nan"))          # falls back to stimuli.json clip_duration_s
        truth_az.append(float(row["SourcePositionAzimuth"]) % 360.0)
        truth_el.append(float(row["SourcePositionElevation"]))
        truth_r.append(float(row["SourcePositionDistance"]) / 100.0)
        a, e, r = xyz_to_azel(row.get("SourcePositionXYZ"))
        xyz_az.append(a); xyz_el.append(e); xyz_r.append(r)
    source_types = sorted({(r.get("SourceType") or "").strip() for r in rows})
    return {
        "trial": np.array(trial, dtype=int),
        "block": np.array(block, dtype=int),
        "onset_unity_s": np.array(onset_s, dtype=float),
        "clip_dur_s": np.array(clip_dur, dtype=float),
        "stim_index": np.full(len(trial), stim_index_val, dtype=int),
        "truth_az": np.array(truth_az, dtype=float),
        "truth_el": np.array(truth_el, dtype=float),
        "truth_r": np.array(truth_r, dtype=float),
        "family": family,
        "source_type": "+".join(source_types),
        "speaker_channel": np.array([_int_or(r.get("SpeakerChannel"), -1) for r in rows], dtype=int),
        # Direction implied by SourcePositionXYZ instead of the logged angles. Identical for
        # every mono and ring session; in the outer VBAP180 sessions XYZ is rotated 180 deg
        # about the vertical for all but the first position (see RINGS_ANALYSIS.md).
        # run_analysis reports which of the two the measured DOAs actually agree with.
        "xyz_az": np.array(xyz_az, dtype=float),
        "xyz_el": np.array(xyz_el, dtype=float),
        "xyz_r": np.array(xyz_r, dtype=float),
    }


def xyz_to_azel(xyz: str | None) -> tuple[float, float, float]:
    """'x;y;z' (metres, Unity: y up, z forward) -> (azimuth clockwise from +z in 0-360 deg,
    elevation deg, distance m), the same convention as SourcePositionAzimuth/Elevation.
    NaNs when the field is missing or malformed."""
    try:
        x, y, z = (float(v) for v in str(xyz).split(";"))
    except (TypeError, ValueError):
        return float("nan"), float("nan"), float("nan")
    if x * x + y * y + z * z < 1e-12:                 # '0;0;0' = no position logged
        return float("nan"), float("nan"), float("nan")
    az = float(np.degrees(np.arctan2(x, z)) % 360.0)
    el = float(np.degrees(np.arctan2(y, np.hypot(x, z))))
    return az, el, float(np.sqrt(x * x + y * y + z * z))


def session_family(folder: Path, csv_path: Path, rows: list[dict], verbose: bool = True) -> str:
    """Stimulus family of one clip-log session.

    1. The ClipName column (what Unity actually played), when it decodes to one family. The ten
       phoneme files ('Ah.wav' ... 'Za.wav') are recognised as phonemes.
    2. Otherwise the FOLDER name, then the CSV filename. The folder comes first because CSV
       names are sometimes copied from another session: the rings recording
       'female_phonemes_outer_mono___2026__11_06__14_45_53' holds a CSV named
       'pink_noise_outer_mono___...'. A disagreement is printed."""
    clip_names = {(r.get("ClipName") or "").strip() for r in rows}
    stems = {Path(cn).stem.lower() for cn in clip_names if cn}
    family, source = None, "ClipName"
    if stems and stems <= PHONEME_CLIPS:
        family = "phonemes"
    else:
        families = set()
        for cn in clip_names:
            try:
                families.add(clip_family(cn))
            except ValueError:
                pass
        if len(families) == 1:
            family = families.pop()
    by_name = {}
    for label, name in (("folder name", Path(folder).name), ("CSV name", Path(csv_path).name)):
        try:
            by_name[label] = clip_family(name)
        except ValueError:
            pass
    if family is None:
        if not by_name:
            raise ValueError(f"Cannot determine the stimulus family of {folder}: ClipNames "
                             f"{sorted(clip_names)[:3]}..., folder and CSV names undecodable")
        source = next(iter(by_name))                  # folder name first, CSV name second
        family = by_name[source]
    disagree = {k: v for k, v in by_name.items() if v != family}
    if disagree and verbose:
        print(f"  [note] {Path(folder).name}: stimulus family '{family}' (from the {source}); "
              + ", ".join(f"the {k} suggests '{v}'" for k, v in disagree.items()))
    return family
