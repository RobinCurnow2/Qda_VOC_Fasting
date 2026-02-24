"""
01_generate_metadata.py

Generate breath_events_with_metadata.csv — the metadata file consumed by all
downstream pyOpenMS processing scripts (06, 07, 08).

This script replaces the manual two-step process of running 00_process_raw_data.py
then 01_detect_breaths.py and manually joining the results. It combines:

  1. TIC extraction from mzML files        (from 00_process_raw_data.py)
  2. Acquisition timestamp extraction       (new — reads mzML file-level metadata)
  3. Breath event detection from TIC        (from 01_detect_breaths.py)
  4. Metadata join from sample_record.csv   (new — joins on File + sample number)

Output columns (matching breath_events_with_metadata.csv):
  sample_name, breath_number, Person_sampled, sample_ID,
  start_time, peak_time, end_time, duration_sec,
  peak_tic, smoothed_peak,
  flow_rate, breath_hold, Fast, sample_time, day,
  true_sample_time, sample_date

Usage:
  python 01_generate_metadata.py

Inputs required:
  files_MZml/          — directory of mzML files
  sample_record.csv    — sample-level metadata (File, sample, Person_sampled, ...)

Output:
  files_processed_samples/breath_events_with_metadata.csv
"""

import os
import glob
import pymzml
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MZML_DIR    = "files_MZml"
SAMPLE_RECORD = "sample_record.csv"
OUT_DIR     = "files_processed_samples"
OUT_CSV     = os.path.join(OUT_DIR, "breath_events_with_metadata.csv")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Manual overrides for samples where auto-detection fails
# Format: {sample_name: {breath_number: (start_min, end_min)}}
# ---------------------------------------------------------------------------
MANUAL_OVERRIDES = {
    '06Nov_09': {
        1: (0.7, 0.97),  # 0:36 - 0:58
    },
    '8Oct_002': {
        5:  (4.833, 5.500),
        7:  (6.417, 6.917),
        10: (9.167, 9.667),
    },
    '8Oct_004': {
        10: (10.000, 10.500),
    },
    '8Oct_005': {
        1: (0.667, 1.250),
        3: (3.000, 3.667),
        5: (5.917, 6.500),
        6: (6.750, 7.250),
    },
    '8Oct_008': {
        5: (6.833, 7.500),
    },
}

# Samples to skip entirely (e.g. too little data)
SKIP_SAMPLES = {'8Oct_006'}


# ---------------------------------------------------------------------------
# Expected breath counts per sample group
# ---------------------------------------------------------------------------
def get_expected_breaths(sample_name: str) -> int:
    if sample_name.startswith('06Nov'):               return 7
    if sample_name.startswith('8Oct'):                return 10
    if sample_name == 'DSD_29Sept2025_011':           return 12
    if sample_name == 'DSD_29Sept2025_019':           return 8
    if sample_name in ('DSD_29Sept2025_014',
                       'DSD_29Sept2025_015'):         return 3
    if sample_name.startswith('DSD'):                 return 4
    return 5


# ---------------------------------------------------------------------------
# Step 1: Extract TIC + acquisition timestamp from each mzML file
# ---------------------------------------------------------------------------
def _read_timestamp_from_xml(mzml_path: str) -> str | None:
    """
    Read startTimeStamp directly from the mzML XML.

    The mzML spec places it as an attribute of the <run> element:
      <run startTimeStamp="2025-09-29T09:14:32Z" ...>

    This is far more reliable than pymzml's run.info dict, which silently
    drops the attribute for some instrument/software combinations (including
    some Waters QDa exports).  We use iterparse so only the opening <run>
    tag is parsed — no need to load the full file into memory.
    """
    import xml.etree.ElementTree as ET

    # mzML files may or may not declare the namespace
    target_local = "run"
    try:
        for event, elem in ET.iterparse(mzml_path, events=("start",)):
            # Strip namespace if present: "{http://...}run" → "run"
            local = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
            if local == target_local:
                ts = elem.attrib.get("startTimeStamp")
                if ts:
                    return ts.strip()
                return None   # <run> found but no attribute — stop searching
    except Exception:
        pass
    return None


def extract_tic_and_timestamp(mzml_path: str) -> tuple[pd.DataFrame, str | None]:
    """
    Returns:
      tic_df   — DataFrame with columns [retention_time_min, tic]
      acq_time — ISO-8601 acquisition start time string, or None

    The timestamp is read directly from the mzML XML <run startTimeStamp="…">
    attribute rather than relying on pymzml's run.info dict, which does not
    expose this field for all instrument/software combinations.
    """
    # Read timestamp from XML first (fast — stops at first <run> tag)
    acq_time = _read_timestamp_from_xml(mzml_path)

    # Then stream spectra with pymzml for TIC extraction
    run = pymzml.run.Reader(mzml_path)
    rows = []
    for spectrum in run:
        if spectrum.ms_level == 1:
            rt  = spectrum.scan_time_in_minutes()
            tic = spectrum.TIC if spectrum.TIC else 0
            rows.append({"retention_time_min": rt, "tic": tic})

    tic_df = pd.DataFrame(rows)
    return tic_df, acq_time


# ---------------------------------------------------------------------------
# Step 2: Detect breath events from TIC (from 01_detect_breaths.py)
# ---------------------------------------------------------------------------
def detect_breaths_from_tic(sample_data: pd.DataFrame, expected_n: int,
                             sigma: float = 3) -> tuple[list, np.ndarray]:
    sample_data = sample_data.sort_values("retention_time_min").reset_index(drop=True)
    times   = sample_data["retention_time_min"].values
    tic     = sample_data["tic"].values
    smoothed = gaussian_filter1d(tic.astype(float), sigma=sigma)

    baseline     = np.percentile(smoothed, 10)
    signal_range = smoothed.max() - baseline

    best_peaks, best_diff = None, float("inf")

    prominence_factors = [0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12,
                          0.1, 0.08, 0.06, 0.05, 0.04, 0.03]
    height_factors     = [0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05, 0.03]

    for pf in prominence_factors:
        for hf in height_factors:
            prominence   = signal_range * pf
            height       = baseline + signal_range * hf
            min_distance = min(50, max(3, len(times) // (expected_n * 5)))

            peaks, properties = find_peaks(smoothed, prominence=prominence,
                                           distance=min_distance, height=height)
            diff = abs(len(peaks) - expected_n)
            if diff < best_diff or (diff == best_diff and best_peaks is not None
                                    and len(peaks) > len(best_peaks)):
                if len(peaks) <= expected_n + 2:
                    best_diff  = diff
                    best_peaks = peaks

            if len(peaks) == expected_n:
                break
        if best_diff == 0:
            break

    peaks = best_peaks if best_peaks is not None else np.array([])

    # Last-resort: very low threshold
    if len(peaks) < expected_n - 1:
        for prom in [0.02, 0.015, 0.01]:
            prominence   = signal_range * prom
            height       = baseline + signal_range * 0.02
            min_distance = min(50, max(2, len(times) // (expected_n * 6)))
            peaks, properties = find_peaks(smoothed, prominence=prominence,
                                           distance=min_distance, height=height)
            if len(peaks) >= expected_n - 1:
                if len(peaks) > expected_n:
                    top_idx = np.argsort(properties["prominences"])[-(expected_n):]
                    peaks   = np.sort(peaks[top_idx])
                break

    breath_events = []
    for peak_idx in peaks:
        peak_time  = times[peak_idx]
        peak_value = smoothed[peak_idx]

        local_start    = max(0, peak_idx - 50)
        local_end      = min(len(smoothed), peak_idx + 50)
        local_baseline = np.percentile(smoothed[local_start:local_end], 20)
        threshold      = local_baseline + (peak_value - local_baseline) * 0.25

        start_idx = peak_idx
        while start_idx > 0 and smoothed[start_idx] > threshold:
            start_idx -= 1

        end_idx = peak_idx
        while end_idx < len(smoothed) - 1 and smoothed[end_idx] > threshold:
            end_idx += 1

        breath_events.append({
            "start_time":    times[start_idx],
            "peak_time":     peak_time,
            "end_time":      times[end_idx],
            "peak_tic":      float(tic[peak_idx]),
            "smoothed_peak": float(smoothed[peak_idx]),
            "duration_sec":  (times[end_idx] - times[start_idx]) * 60,
        })

    return breath_events, smoothed


def apply_manual_overrides(breath_events: list, sample_name: str,
                           times: np.ndarray, tic: np.ndarray,
                           smoothed: np.ndarray) -> list:
    if sample_name not in MANUAL_OVERRIDES:
        return breath_events
    for breath_num, (start_min, end_min) in MANUAL_OVERRIDES[sample_name].items():
        if breath_num > len(breath_events):
            continue
        mask = (times >= start_min) & (times <= end_min)
        if not mask.any():
            continue
        region_indices = np.where(mask)[0]
        peak_idx       = region_indices[int(np.argmax(smoothed[mask]))]
        breath_events[breath_num - 1] = {
            "start_time":    start_min,
            "peak_time":     times[peak_idx],
            "end_time":      end_min,
            "peak_tic":      float(tic[peak_idx]),
            "smoothed_peak": float(smoothed[peak_idx]),
            "duration_sec":  (end_min - start_min) * 60,
        }
    return breath_events


# ---------------------------------------------------------------------------
# Step 3: Load sample_record.csv and build lookup keyed by (File, sample)
# ---------------------------------------------------------------------------
def load_sample_record(path: str) -> pd.DataFrame:
    sr = pd.read_csv(path)
    sr.columns = [c.strip() for c in sr.columns]
    sr["sample"] = pd.to_numeric(sr["sample"], errors="coerce")

    # Normalise sample_time: store as string (e.g. "1100") and also parse to
    # a zero-padded HH:MM string for use in true_sample_time construction
    if "sample_time" in sr.columns:
        sr["sample_time"] = sr["sample_time"].astype(str).str.strip()

    return sr


def get_record(sr: pd.DataFrame, file_name: str, breath_num: int) -> pd.Series | None:
    """Return the sample_record row for a given file and 1-based breath number."""
    match = sr[(sr["File"] == file_name) & (sr["sample"] == breath_num)]
    if match.empty:
        return None
    return match.iloc[0]


# ---------------------------------------------------------------------------
# Step 4: Construct true_sample_time
# ---------------------------------------------------------------------------
# Known calendar dates per filename prefix — used as fallback when the mzML
# acquisition timestamp is unavailable or unparseable.
PREFIX_DATE_MAP = {
    "8Oct":           "2025-10-08",
    "06Nov":          "2025-11-06",
    "07Nov":          "2025-11-07",
    "DSD_29Sept2025": "2025-09-29",
}


def make_true_sample_time(acq_time: str | None, file_name: str,
                           sample_time_str: str | None) -> str | None:
    """
    true_sample_time priority:
      1. Acquisition timestamp from mzML metadata (most accurate).
         Returned as-is (with trailing Z added if absent).
      2. Constructed from filename prefix date + sample_time from sample_record
         (e.g. '8Oct' + '1030' → '2025-10-08T10:30:00Z').
      3. Date-only string from filename prefix (e.g. '2025-09-29') when
         sample_time is unavailable — covers DSD files where sample_record
         has no sample_time column filled in.
      4. None if no date information is available at all.
    """
    # Option 1: mzML acquisition timestamp (from XML <run startTimeStamp="…">)
    if acq_time:
        ts = str(acq_time).strip()
        if ts and not ts.endswith("Z") and "+" not in ts and "T" in ts:
            ts += "Z"
        return ts

    # Resolve known date from filename prefix
    file_date = None
    for prefix, date_str in PREFIX_DATE_MAP.items():
        if file_name.startswith(prefix):
            file_date = date_str
            break

    # Option 2: date + sample_time from sample_record
    if file_date and sample_time_str and sample_time_str not in ("nan", "", "None"):
        t = sample_time_str.zfill(4)   # e.g. "930" → "0930"
        try:
            return f"{file_date}T{t[:2]}:{t[2:]}:00Z"
        except Exception:
            pass

    # Option 3: date-only fallback — records the known collection date even
    # when exact time is unavailable. sample_time will remain None for these rows
    # so time-of-day filters won't match them spuriously.
    if file_date:
        return file_date   # ISO date string only, no time component

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    mzml_files = sorted(glob.glob(os.path.join(MZML_DIR, "*.mzML")))
    if not mzml_files:
        print(f"No mzML files found in {MZML_DIR}/")
        return
    print(f"Found {len(mzml_files)} mzML files\n")

    sr = load_sample_record(SAMPLE_RECORD)
    print(f"Loaded sample_record.csv: {len(sr)} rows\n")

    all_rows = []

    for mzml_path in mzml_files:
        sample_name = os.path.splitext(os.path.basename(mzml_path))[0]

        if sample_name in SKIP_SAMPLES:
            print(f"  Skipping {sample_name} (in SKIP_SAMPLES)")
            continue

        print(f"Processing {sample_name}...")

        # --- Extract TIC and acquisition time ---
        try:
            tic_df, acq_time = extract_tic_and_timestamp(mzml_path)
        except Exception as e:
            print(f"  ERROR reading mzML: {e}")
            continue

        if tic_df.empty:
            print(f"  No spectra found; skipping.")
            continue

        # --- Detect breath events ---
        expected_n    = get_expected_breaths(sample_name)
        breath_events, smoothed = detect_breaths_from_tic(tic_df, expected_n)

        times = tic_df.sort_values("retention_time_min")["retention_time_min"].values
        tics  = tic_df.sort_values("retention_time_min")["tic"].values
        breath_events = apply_manual_overrides(breath_events, sample_name,
                                               times, tics, smoothed)

        n_detected = len(breath_events)
        status = "✓" if n_detected == expected_n else f"(expected {expected_n})"
        ts_source = "mzML timestamp" if acq_time else "prefix fallback"
        print(f"  {n_detected} breaths detected {status}  |  acq_time: {acq_time!r} ({ts_source})")

        # --- Join metadata for each breath ---
        for i, event in enumerate(breath_events):
            breath_num = i + 1
            rec = get_record(sr, sample_name, breath_num)

            # Fields from sample_record
            person      = rec["Person_sampled"]   if rec is not None else None
            sample_id   = rec["sample_ID"]        if rec is not None else None
            flow_rate   = rec.get("flow_rate")    if rec is not None else None
            breath_hold = rec.get("breath_hold")  if rec is not None else None
            fast        = rec.get("Fast")         if rec is not None else None
            sample_time = rec.get("sample_time")  if rec is not None else None
            day         = rec.get("day")          if rec is not None else None

            # Construct true_sample_time
            true_ts = make_true_sample_time(
                acq_time, sample_name,
                str(sample_time) if sample_time is not None else None
            )

            # sample_date and time-of-day derived from true_sample_time.
            # For files with no sample_time/day in sample_record (e.g. DSD),
            # we parse both from the mzML acquisition timestamp so that
            # downstream scripts can filter by time of day and calendar date.
            sample_date = None
            ts_parsed   = None
            if true_ts:
                try:
                    ts_parsed   = pd.to_datetime(true_ts, utc=True)
                    sample_date = ts_parsed.date().isoformat()
                except Exception:
                    pass

            # Fill sample_time from timestamp when missing in sample_record
            if (sample_time is None or str(sample_time).strip() in ("", "nan", "None"))                     and ts_parsed is not None:
                # Express as HHMM integer matching the convention for 8Oct/06Nov
                sample_time = ts_parsed.hour * 100 + ts_parsed.minute

            # Fill day from timestamp when missing — expressed as day-of-year
            # offset from the earliest date seen for this sample prefix, so
            # day=1 means the first calendar day samples were collected.
            # We store the raw ISO date and let downstream resolve relative day
            # if needed; for DSD files day remains None since they are all
            # collected on the same day.
            if (day is None or str(day).strip() in ("", "nan", "None"))                     and ts_parsed is not None:
                day = None   # DSD files are single-session; day ordering not meaningful

            duration    = event["end_time"] - event["start_time"]
            mid_start   = event["start_time"] + 0.25 * duration
            mid_end     = event["end_time"]   - 0.25 * duration

            all_rows.append({
                "sample_name":      sample_name,
                "breath_number":    breath_num,
                "Person_sampled":   person,
                "sample_ID":        sample_id,
                "start_time":       event["start_time"],
                "peak_time":        event["peak_time"],
                "end_time":         event["end_time"],
                "mid_start_time":   mid_start,
                "mid_end_time":     mid_end,
                "duration_sec":     event["duration_sec"],
                "peak_tic":         event["peak_tic"],
                "smoothed_peak":    event["smoothed_peak"],
                "flow_rate":        flow_rate,
                "breath_hold":      breath_hold,
                "Fast":             fast,
                "sample_time":      sample_time,
                "day":              day,
                "true_sample_time": true_ts,
                "sample_date":      sample_date,
            })

    df_out = pd.DataFrame(all_rows)

    # Column order to match target file exactly
    col_order = [
        "sample_name", "breath_number", "Person_sampled", "sample_ID",
        "start_time", "peak_time", "end_time", "mid_start_time", "mid_end_time", "duration_sec",
        "peak_tic", "smoothed_peak",
        "flow_rate", "breath_hold", "Fast", "sample_time", "day",
        "true_sample_time", "sample_date",
    ]
    df_out = df_out[[c for c in col_order if c in df_out.columns]]

    df_out.to_csv(OUT_CSV, index=False)
    print(f"\n{'='*60}")
    print(f"Saved: {OUT_CSV}")
    print(f"  {len(df_out)} breath events across "
          f"{df_out['sample_name'].nunique()} samples")
    print(f"  Persons: {sorted(df_out['Person_sampled'].dropna().unique())}")
    print(f"  Dates:   {sorted(df_out['sample_date'].dropna().unique())}")
    print(f"{'='*60}")

    return df_out


if __name__ == "__main__":
    main()