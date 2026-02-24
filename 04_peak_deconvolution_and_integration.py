"""
06_pyopenms_deconvolve_integrate.py

Deconvolute and integrate mass traces from breath/ambient windows using PyOpenMS,
then label each trace with a broad nominal m/z to produce a dense, consistent
feature set across all breaths.

Design
------
The Waters QDa is a unit-resolution instrument with ~±0.15 Da mass accuracy.
This creates two problems for naïve pivoting:

  1. The same ion appears at slightly different m/z values scan-to-scan, so
     MassTraceDetection (MTD) may split it across multiple traces unless the
     ppm tolerance is wide enough.

  2. Even after MTD assembles a trace, its centroid (e.g. 104.87) will differ
     slightly between breaths (e.g. 104.91 in the next file), creating dozens
     of near-duplicate columns in the pivot matrix — the sparsity problem.

Solution
--------
  Stage 1 — PER-BREATH MTD + EPD (proper chromatographic deconvolution)
    For each breath/ambient event window:
      a. Crop the MSExperiment to [start_rt, end_rt].
      b. Centroid if profile-mode (SavitzkyGolay + PeakPickerIterative).
      c. Run MassTraceDetection with wide ppm tolerance (~1000 ppm ≡ 0.15 Da
         at m/z 150) so scan-to-scan drift within one trace is absorbed.
      d. Run ElutionPeakDetection to split overlapping elution peaks and
         estimate proper chromatographic peak widths.
      e. Compute integrated area (computePeakArea) for each trace.

  Stage 2 — NOMINAL M/Z LABELLING (broad labels, low sparsity)
    After MTD/EPD, snap each trace's centroid to the nearest LABEL_STEP
    (default 0.5 Da) nominal m/z label, e.g.:
        104.87  →  "105.0"
        105.31  →  "105.5"
    This label is the feature column name in the pivot matrix.  Every breath
    that detects any ion within ±LABEL_STEP/2 of a nominal mass contributes
    to the same column, so the matrix is dense by construction — no post-hoc
    consensus grid needed.

    LABEL_STEP = 0.5 Da was chosen because:
      - It is wider than the QDa's mass accuracy (absorbs inter-breath drift).
      - It is narrower than 1 Da (the original bin width), giving better
        mass resolution while still being unambiguous.
      - Adjacent 0.5 Da labels are separated by 0.5 Da, so there is no
        overlap between bins.

  The 07 pivot script receives a column called `mz_nominal` (string, e.g.
  "105.0") and pivots on it directly — no consensus grid step required.

Outputs under files_deconvolved_and_integrated_pyopenms/:
  - <sample>_deconvolved_summary.csv  : one row per (breath × trace)
  - <sample>_tic_summary.csv          : one row per breath
  - all_traces_summary.csv            : consolidated (fed into 07)
  - all_tic_summary.csv               : consolidated TIC

Usage:
  conda run -n pyopenms_env python 06_pyopenms_deconvolve_integrate.py
"""

import os
import glob
import numpy as np
import pandas as pd
import pyopenms as oms

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
IN_DIR    = "files_MZml"
META_PATH = os.path.join("breath_events_with_metadata.csv")
OUT_DIR   = "files_deconvolved_and_integrated_pyopenms"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Tuning parameters
# ---------------------------------------------------------------------------

# MTD mass error tolerance in ppm.  For a QDa with ~0.15 Da accuracy at m/z 150,
# this is ~1000 ppm.  This is intentionally wide: it allows MTD to stitch
# together scan-to-scan peaks that drift slightly in m/z, rather than treating
# them as separate traces.
MTD_MASS_ERROR_PPM = 1000.0

# Absolute intensity floor.  Set to roughly 2× your instrument baseline noise.
# Peaks below this are ignored by MTD.
MTD_NOISE_THRESHOLD = 500.0

# Minimum number of consecutive spectra required to form a trace.
# Set to 2 so even a 2-point trace (common in short breath windows) is kept.
MTD_MIN_TRACE_LENGTH = 1

# EPD width filtering mode.  "fixed" is more stable than "auto" for the short
# RT windows of individual breath events.
EPD_WIDTH_FILTERING = "fixed"

# Nominal m/z label step in Da.
# Each detected trace is rounded to the nearest multiple of this value.
#   0.5 Da → labels at 30.0, 30.5, 31.0, 31.5, …
#   1.0 Da → labels at 30, 31, 32, … (coarser, matches original bin approach)
# Decrease if you want finer mass resolution; increase to further reduce sparsity.
LABEL_STEP = 1.0

# Custom label overrides for specific ions where automatic rounding misbehaves.
# The QDa's ~±0.3 Da accuracy can push a trace centroid past a bin boundary,
# sending it to the wrong label (e.g. m/z 59 reported at 59.3 → snaps to "59.5"
# instead of "59.0").  Add entries here as:
#   nominal_label_string: (lo_inclusive, hi_exclusive)
# Any trace whose mz_centroid falls within [lo, hi) is assigned that label,
# taking priority over the automatic LABEL_STEP rounding.
# The label string must follow the same format as nominal_label() produces,
# i.e. one decimal place for LABEL_STEP=0.5  →  "59.0", "133.0" etc.
CUSTOM_LABELS: dict[str, tuple[float, float]] = {
    "59.0": (58.5, 59.5),   # acetone / propanal — QDa sometimes reports at 59.3+
    # Add further overrides below as needed, e.g.:
    # "133.0": (132.5, 133.5),
}

# M/Z range to cover (QDa range).  Traces outside this are discarded.
MZ_MIN = 30.0
MZ_MAX = 300.0

# Print all valid MTD/EPD parameter names (useful when upgrading PyOpenMS)
PRINT_PARAMS = False


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def load_metadata() -> pd.DataFrame:
    df = pd.read_csv(META_PATH)
    if "true_sample_time" in df.columns:
        dt = pd.to_datetime(df["true_sample_time"], errors="coerce", utc=True)
        df["sample_date"] = dt.dt.date.astype(str)
    else:
        df["sample_date"] = None
    return df


def get_events_for_sample(meta: pd.DataFrame, sample_base: str) -> pd.DataFrame:
    events = meta[meta["sample_name"] == sample_base].copy().reset_index(drop=True)
    # Convert start/end times from minutes to seconds
    for col, sec_col in [("start_time",     "start_time_sec"),
                         ("end_time",       "end_time_sec"),
                         ("mid_start_time", "mid_start_time_sec"),
                         ("mid_end_time",   "mid_end_time_sec")]:
        if col in events.columns and sec_col not in events.columns:
            events[sec_col] = pd.to_numeric(events[col], errors="coerce") * 60.0
    return events


# ---------------------------------------------------------------------------
# Nominal m/z labelling
# ---------------------------------------------------------------------------

def nominal_label(mz: float, step: float = LABEL_STEP) -> str:
    """
    Snap an m/z value to the nearest multiple of `step` and return as a
    formatted string.

    Before applying automatic rounding, checks CUSTOM_LABELS: if the mz falls
    within the [lo, hi) window of any custom entry, that label is returned
    directly.  This corrects cases where QDa mass drift pushes a trace centroid
    past a bin boundary (e.g. m/z 59 ion reported at 59.3 → would normally
    snap to "59.5", but the custom rule keeps it in "59.0").

    Examples (step=0.5, no custom override):
        104.87  →  "105.0"
        104.63  →  "104.5"
        105.25  →  "105.5"
    """
    # Custom overrides take priority
    for label, (lo, hi) in CUSTOM_LABELS.items():
        if lo <= mz < hi:
            return label

    # Default: round to nearest LABEL_STEP multiple
    snapped = round(round(mz / step) * step, 4)
    decimal_places = max(1, len(str(step).rstrip("0").split(".")[-1]))
    return f"{snapped:.{decimal_places}f}"


# ---------------------------------------------------------------------------
# Centroiding (profile mode only)
# ---------------------------------------------------------------------------

def ensure_centroid(exp: oms.MSExperiment) -> oms.MSExperiment:
    """Smooth + centroid if profile-mode; return as-is if already centroided."""
    if exp.getNrSpectra() == 0:
        return exp
    if exp[0].getType() != oms.SpectrumSettings.SpectrumType.PROFILE:
        return exp  # already centroided

    smoother = oms.SavitzkyGolayFilter()
    sp = smoother.getParameters()
    sp.setValue("frame_length", 11)
    sp.setValue("polynomial_order", 3)
    smoother.setParameters(sp)
    smoother.filterExperiment(exp)

    picked = oms.MSExperiment()
    picker  = oms.PeakPickerIterative()
    pp = picker.getParameters()
    pp.setValue("peak_width",       0.7)
    pp.setValue("signal_to_noise_", 3.0)
    pp.setValue("nr_iterations_",   5)
    picker.setParameters(pp)
    for spec in exp:
        out_spec = oms.MSSpectrum()
        picker.pick(spec, out_spec)
        picked.addSpectrum(out_spec)
    picked.updateRanges()
    return picked


# ---------------------------------------------------------------------------
# Mass trace detection on a single breath crop
# ---------------------------------------------------------------------------

def _print_params(label: str, obj) -> None:
    params = obj.getDefaults()
    print(f"\n  [{label} valid parameters]")
    for k in params.keys():
        print(f"    {k.decode()} = {params[k.decode()]}")


def detect_traces(breath_exp: oms.MSExperiment) -> list:
    """
    Run MassTraceDetection + ElutionPeakDetection on a single breath window.

    Returns a list of MassTrace objects (one per detected elution peak).
    Returns [] if the window has too few spectra.
    """
    if breath_exp.getNrSpectra() < MTD_MIN_TRACE_LENGTH:
        return []

    # --- MassTraceDetection ---
    mtd = oms.MassTraceDetection()
    if PRINT_PARAMS:
        _print_params("MassTraceDetection", mtd)

    mtd_params = mtd.getDefaults()
    mtd_params.setValue("mass_error_ppm",     MTD_MASS_ERROR_PPM)
    mtd_params.setValue("noise_threshold_int", MTD_NOISE_THRESHOLD)
    mtd_params.setValue("min_trace_length",   float(MTD_MIN_TRACE_LENGTH))
    mtd.setParameters(mtd_params)

    raw_traces = []
    mtd.run(breath_exp, raw_traces, 0)  # 0 = no cap on trace count

    if not raw_traces:
        return []

    # --- ElutionPeakDetection ---
    epd = oms.ElutionPeakDetection()
    if PRINT_PARAMS:
        _print_params("ElutionPeakDetection", epd)

    epd_params = epd.getDefaults()
    epd_params.setValue("width_filtering", EPD_WIDTH_FILTERING)
    epd.setParameters(epd_params)

    split_traces = []
    epd.detectPeaks(raw_traces, split_traces)
    return split_traces


# ---------------------------------------------------------------------------
# m/z half-width estimation
# ---------------------------------------------------------------------------

def mz_half_width(trace: oms.MassTrace) -> float:
    """
    Intensity-weighted m/z standard deviation across the trace.
    Falls back to a nominal QDa half-width if getCentroidSD() returns 0.
    """
    FALLBACK = 0.15
    try:
        sd = float(trace.getCentroidSD())
        return sd if sd > 0 else FALLBACK
    except Exception:
        return FALLBACK


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------

def process_one(mzml_path: str, meta: pd.DataFrame):
    base = os.path.splitext(os.path.basename(mzml_path))[0]
    print(f"\n{'='*60}")
    print(f"Sample: {base}")

    events = get_events_for_sample(meta, base)
    if events.empty:
        print("  No breath events found in metadata; skipping.")
        return None, None

    # Load the full file once; centroid once if profile-mode
    exp_full = oms.MSExperiment()
    oms.MzMLFile().load(mzml_path, exp_full)
    print(f"  Loaded {exp_full.getNrSpectra()} spectra")
    exp_full = ensure_centroid(exp_full)

    # Use middle 50% of each breath window to avoid edge artefacts:
    # the first and last 25% tend to contain flush/dead-volume signal
    # and the tail dropping back to background.
    start_col = "mid_start_time_sec" if "mid_start_time_sec" in events.columns else "start_time_sec"
    end_col   = "mid_end_time_sec"   if "mid_end_time_sec"   in events.columns else "end_time_sec"

    trace_rows = []
    tic_rows   = []

    for _, event in events.iterrows():
        rt_start = float(event[start_col])
        rt_end   = float(event[end_col])
        breath_n = int(event["breath_number"])

        # --- 1. Crop to this breath/ambient window only ---
        breath_exp = oms.MSExperiment()
        for spec in exp_full:
            if rt_start <= spec.getRT() <= rt_end:
                breath_exp.addSpectrum(spec)
        breath_exp.updateRanges()
        n_spectra = breath_exp.getNrSpectra()

        if n_spectra == 0:
            print(f"  Event {breath_n:3d}: no spectra in "
                  f"[{rt_start:.1f}, {rt_end:.1f}] s — skipping")
            tic_rows.append(_tic_row(event, base, 0.0, 0))
            continue

        # --- 2. MTD + EPD deconvolution on this window only ---
        traces = detect_traces(breath_exp)
        print(f"  Event {breath_n:3d}: {n_spectra} spectra → {len(traces)} traces"
              f"  [{rt_start:.1f}–{rt_end:.1f} s]")

        breath_tic = 0.0
        for trace in traces:
            centroid_mz = float(trace.getCentroidMZ())

            # Discard traces outside the QDa m/z range
            if not (MZ_MIN <= centroid_mz <= MZ_MAX):
                continue

            # Core measurements
            area       = float(trace.computePeakArea())
            centroid_rt = float(trace.getCentroidRT())
            fwhm       = float(trace.getFWHM())
            trace_len  = float(trace.getTraceLength())
            hw         = mz_half_width(trace)
            breath_tic += area

            # --- Broad nominal label ---
            # Snap the centroid to the nearest LABEL_STEP multiple.
            # This is the feature column name used in the pivot matrix.
            # Traces within ±LABEL_STEP/2 of the same nominal mass will
            # collapse to the same column, eliminating inter-breath drift.
            nom_label = nominal_label(centroid_mz)

            trace_rows.append({
                # Identity
                "sample_name":         base,
                "breath_number":       breath_n,
                "Person_sampled":      event.get("Person_sampled", None),
                "true_sample_time":    event.get("true_sample_time", None),
                "sample_date":         event.get("sample_date", None),
                # Feature label — used as the pivot column in 07
                "mz_nominal":          nom_label,
                # Exact measurements (retained for QC and diagnostics)
                "mz_centroid":         round(centroid_mz, 4),
                "mz_half_width_da":    round(hw, 4),
                "mz_lo":               round(centroid_mz - hw, 4),
                "mz_hi":               round(centroid_mz + hw, 4),
                # Integrated area from EPD (the primary feature value)
                "sum_intensity":       area,
                # Chromatographic shape (QC)
                "rt_centroid_s":       round(centroid_rt, 2),
                "rt_fwhm_s":           round(fwhm, 2),
                "rt_trace_length_s":   round(trace_len, 2),
                "n_spectra_in_breath": n_spectra,
            })

        tic_rows.append(_tic_row(event, base, breath_tic, len(traces)))

    df_traces = pd.DataFrame(trace_rows)
    df_tic    = pd.DataFrame(tic_rows)

    out_t = os.path.join(OUT_DIR, f"{base}_deconvolved_summary.csv")
    out_i = os.path.join(OUT_DIR, f"{base}_tic_summary.csv")
    df_traces.to_csv(out_t, index=False)
    df_tic.to_csv(out_i,    index=False)
    print(f"  Saved: {out_t}  ({len(df_traces)} trace rows)")

    return df_traces, df_tic


def _tic_row(event: pd.Series, base: str, tic: float, n_traces: int) -> dict:
    return {
        "sample_name":      base,
        "breath_number":    int(event["breath_number"]),
        "Person_sampled":   event.get("Person_sampled", None),
        "true_sample_time": event.get("true_sample_time", None),
        "sample_date":      event.get("sample_date", None),
        "sum_tic":          tic,
        "trace_count":      n_traces,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    meta  = load_metadata()
    files = sorted(glob.glob(os.path.join(IN_DIR, "*.mzML")))
    if not files:
        print(f"No mzML files found in {IN_DIR}/")
        return

    print(f"Found {len(files)} mzML files")
    print(f"MTD mass_error_ppm : {MTD_MASS_ERROR_PPM} (~{MTD_MASS_ERROR_PPM*150/1e6:.2f} Da at m/z 150)")
    print(f"MTD noise floor    : {MTD_NOISE_THRESHOLD}")
    print(f"Nominal label step : {LABEL_STEP} Da  "
          f"(tolerance ±{LABEL_STEP/2} Da per label)")
    print(f"M/Z range          : {MZ_MIN}–{MZ_MAX} Da")
    print(f"Output dir         : {OUT_DIR}/\n")

    all_traces, all_tic = [], []

    for path in files:
        try:
            df_t, df_i = process_one(path, meta)
            if df_t is not None and not df_t.empty:
                all_traces.append(df_t)
            if df_i is not None and not df_i.empty:
                all_tic.append(df_i)
        except Exception as e:
            print(f"  Error processing {path}: {e}")
            import traceback; traceback.print_exc()
            continue

    if all_traces:
        df_all = pd.concat(all_traces, ignore_index=True)
        out = os.path.join(OUT_DIR, "all_traces_summary.csv")
        df_all.to_csv(out, index=False)
        print(f"\nConsolidated traces : {out}  ({len(df_all)} rows)")
        print(f"  Unique nominal m/z labels : {df_all['mz_nominal'].nunique()}")
        print(f"  Unique samples            : {df_all['sample_name'].nunique()}")

        # Show the nominal label density: how many breaths see each label
        n_breaths = df_all.groupby(["sample_name", "breath_number"]).ngroups
        label_coverage = (
            df_all.groupby("mz_nominal")["breath_number"]
            .count()
            .sort_values(ascending=False)
        )
        print(f"\n  Top 20 most-observed nominal m/z labels:")
        print(f"  {'Label':>8}  {'N traces':>10}  {'Coverage':>10}")
        for lbl, cnt in label_coverage.head(20).items():
            print(f"  {lbl:>8}  {cnt:>10}  {cnt/n_breaths*100:>9.1f}%")
    else:
        print("No trace data generated.")

    if all_tic:
        df_all_tic = pd.concat(all_tic, ignore_index=True)
        out_tic = os.path.join(OUT_DIR, "all_tic_summary.csv")
        df_all_tic.to_csv(out_tic, index=False)
        print(f"\nConsolidated TIC    : {out_tic}")
    else:
        print("No TIC data generated.")


if __name__ == "__main__":
    main()