"""
07_timeseries_by_mz.py

Timeseries and boxplots for selected m/z values, grouped by filename prefix
(06Nov, 8Oct).

Extraction method
-----------------
Reads directly from the mzML files — the same raw data shown in the EIC plots
(script 09).  For each breath event, the middle 50% of the window is used
(matching the crop applied in script 06 for the PCA feature matrix).

Within that window, every spectrum is queried for signal in
[mz_target - MZ_TOLERANCE, mz_target + MZ_TOLERANCE].  The per-breath value
is the trapezoid-rule integral of those per-scan intensities over time
(units: intensity·seconds), which is directly comparable to what you see as
peak area in the EIC.  This approach:

  - Guarantees a value for every breath where any raw signal exists
  - Is not affected by MTD noise threshold or minimum trace length
  - Produces intensities that match the EIC plots by construction
  - Handles scan-to-scan m/z drift transparently (the window covers it)

Inputs
------
  files_MZml/*.mzML
  files_processed_samples/breath_events_with_metadata.csv

Output
------
  results_timeseries/
    mz{mz}_timeseries_{prefix}_corr{pct}pct.png
    mz{mz}_box_{prefix}_corr{pct}pct.png
    mz{mz}_{prefix}_corr{pct}pct.csv
"""

import os
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import pyopenms as oms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE      = Path(os.path.dirname(os.path.abspath(__file__)))
MZML_DIR  = BASE / "files_MZml"
META_PATH = BASE / "breath_events_with_metadata.csv"
OUT_DIR   = BASE / "results_timeseries"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Extraction half-width in Da.  Wide enough to catch QDa scan-to-scan drift
# (~±0.3 Da) but narrow enough to exclude adjacent nominal masses.
# 0.45 Da → window is [mz - 0.45, mz + 0.45], matching script 09 (EIC plots).
MZ_TOLERANCE = 0.45

COLOR_MAP = {
    "Volunteer 1": "tab:orange",
    "Volunteer 2": "tab:blue",
    "Volunteer 3": "tab:cyan",
    "ambient":     "gray",
    "unknown":     "tab:green",
}

# ---------------------------------------------------------------------------
# mzML cache — load each file once per script run
# ---------------------------------------------------------------------------
_EXP_CACHE: dict[str, oms.MSExperiment] = {}

def _load_exp(mzml_path: Path) -> oms.MSExperiment:
    key = str(mzml_path)
    if key not in _EXP_CACHE:
        exp = oms.MSExperiment()
        oms.MzMLFile().load(key, exp)
        _EXP_CACHE[key] = exp
    return _EXP_CACHE[key]


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def extract_peak_area(mzml_path: Path, start_min: float, end_min: float,
                      mz_target: float, tol: float = MZ_TOLERANCE) -> tuple[float, int]:
    """
    Integrate the m/z signal within [mz_target-tol, mz_target+tol] across the
    middle 50% of [start_min, end_min] using the trapezoid rule.

    Returns (area, n_spectra_with_signal).
    Returns (0.0, 0) if no spectra fall in the window.

    Retention times in mzML are seconds; metadata times are minutes.
    """
    start_sec = start_min * 60.0
    end_sec   = end_min   * 60.0
    dur       = end_sec - start_sec
    if dur <= 0:
        return 0.0, 0

    mid_start = start_sec + 0.25 * dur
    mid_end   = end_sec   - 0.25 * dur
    lo, hi    = mz_target - tol, mz_target + tol

    exp = _load_exp(mzml_path)

    rts, ints = [], []
    for spec in exp:
        rt = spec.getRT()
        if not (mid_start <= rt <= mid_end):
            continue
        mzs, intensities = spec.get_peaks()
        mask = (mzs >= lo) & (mzs <= hi)
        rts.append(rt)
        ints.append(float(intensities[mask].sum()) if mask.any() else 0.0)

    if len(rts) == 0:
        return 0.0, 0

    rts  = np.array(rts)
    ints = np.array(ints)

    # Trapezoid integration over time (intensity · seconds)
    area = float(np.trapezoid(ints, rts)) if len(rts) > 1 else float(ints[0])
    n_sig = int((ints > 0).sum())
    return area, n_sig


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def time_to_minutes(day, sample_time) -> float | None:
    if pd.isna(day) or pd.isna(sample_time):
        return None
    try:
        hours      = int(sample_time) // 100
        mins       = int(sample_time) % 100
        day_offset = (int(day) - 1) * 1440
        return day_offset + hours * 60 + mins
    except Exception:
        return None


def format_label_for_min(t: int, date_prefix: str) -> str:
    day         = 1 if t < 1440 else 2
    mins_in_day = t if t < 1440 else t - 1440
    h, m        = divmod(mins_in_day, 60)
    if date_prefix == "06Nov":
        date_str = "Day 1" if day == 1 else "Day 2"
    elif date_prefix == "8Oct":
        date_str = "Day 1" if day == 1 else "Day 2"
    else:
        date_str = f"D{day}"
    return f"{date_str}, {h:02d}:{m:02d}"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_meta() -> pd.DataFrame:
    if not META_PATH.exists():
        raise FileNotFoundError(f"Missing metadata: {META_PATH}")
    m = pd.read_csv(META_PATH)
    m["breath_number"] = pd.to_numeric(m["breath_number"], errors="coerce")
    m["day"]           = pd.to_numeric(m["day"],           errors="coerce")
    m["sample_time"]   = pd.to_numeric(m["sample_time"],   errors="coerce")
    return m


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_group(meta: pd.DataFrame, mz: float, date_prefix: str) -> pd.DataFrame:
    """
    Extract trapezoid-integrated peak area for `mz` from every breath event
    in `date_prefix` samples, reading directly from the mzML files.

    Every breath in metadata gets a row.  Breaths where no signal was found
    get area = 0 and n_spectra = 0 rather than being silently dropped.
    """
    rows_meta = meta[
        meta["sample_name"].astype(str).str.startswith(date_prefix)
    ].copy()

    if rows_meta.empty:
        print(f"  No metadata rows for prefix '{date_prefix}'")
        return pd.DataFrame()

    results = []
    for sample_name, grp in rows_meta.groupby("sample_name"):
        mzml_path = MZML_DIR / f"{sample_name}.mzML"
        if not mzml_path.exists():
            print(f"  Missing mzML: {mzml_path} — skipping")
            continue

        print(f"  {sample_name}  ({len(grp)} events)", end="", flush=True)

        for _, ev in grp.iterrows():
            # Use mid_start/end if script 01 has been re-run; fall back to
            # computing them manually from start/end times.
            if "mid_start_time" in ev.index and pd.notna(ev.get("mid_start_time")):
                start_min = float(ev["mid_start_time"])
                end_min   = float(ev["mid_end_time"])
            else:
                s, e      = float(ev["start_time"]), float(ev["end_time"])
                dur       = e - s
                start_min = s + 0.25 * dur
                end_min   = e - 0.25 * dur

            area, n_sig = extract_peak_area(mzml_path, start_min, end_min, mz)

            results.append({
                "sample_name":    sample_name,
                "breath_number":  int(ev["breath_number"]),
                "Person_sampled": str(ev["Person_sampled"]).strip(),
                "mz_peak_area":   area,
                "n_spectra":      n_sig,
                "flow_rate":      ev.get("flow_rate",    np.nan),
                "breath_hold":    ev.get("breath_hold",  np.nan),
                "day":            ev.get("day",          np.nan),
                "sample_time":    ev.get("sample_time",  np.nan),
            })

        n_zero = sum(1 for r in results[-len(grp):] if r["mz_peak_area"] == 0)
        print(f"  → {n_zero} zero-signal breaths" if n_zero else "  ✓")

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Ambient correction
# ---------------------------------------------------------------------------

def apply_ambient_correction(df: pd.DataFrame,
                              correction_factor: float = 0.0) -> pd.DataFrame:
    out = []
    for sample in df["sample_name"].unique():
        sdf = df[df["sample_name"] == sample].copy()
        amb = sdf[sdf["Person_sampled"] == "ambient"]
        non = sdf[sdf["Person_sampled"] != "ambient"]
        ambient_avg = amb["mz_peak_area"].mean() if len(amb) > 0 else 0.0
        for _, r in amb.iterrows():
            d = r.to_dict()
            d["ambient_avg"]  = ambient_avg
            d["mz_corrected"] = r["mz_peak_area"]
            out.append(d)
        correction = correction_factor * ambient_avg
        for _, r in non.iterrows():
            d = r.to_dict()
            d["ambient_avg"]  = ambient_avg
            d["mz_corrected"] = max(0.0, r["mz_peak_area"] - correction)
            out.append(d)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_timeseries(df: pd.DataFrame, mz: float, date_prefix: str,
                    correction_pct: int = 0):
    val = "mz_corrected" if "mz_corrected" in df.columns else "mz_peak_area"
    df  = df.copy()
    df["time_minutes"] = df.apply(
        lambda r: time_to_minutes(r["day"], r["sample_time"]), axis=1
    )

    no_time = df["time_minutes"].isna()
    if no_time.any():
        print(f"  WARNING: {no_time.sum()} rows have no day/sample_time — "
              f"dropped from plot (check metadata for these samples):")
        print(df[no_time][["sample_name", "breath_number",
                            "Person_sampled"]].to_string(index=False))
    df = df[~no_time]

    if df.empty:
        print(f"  No plottable data for {date_prefix} m/z {mz}")
        return

    if correction_pct > 0:
        df = df[df["Person_sampled"] != "ambient"]

    fig, ax = plt.subplots(figsize=(12, 6))
    times = sorted(df["time_minutes"].unique())

    for person in sorted(df["Person_sampled"].unique()):
        pdf   = df[df["Person_sampled"] == person]
        color = COLOR_MAP.get(person, "gray")

        ax.scatter(pdf["time_minutes"], pdf[val],
                   color=color, alpha=0.25, s=20, zorder=1)

        stats = (
            pdf.groupby("time_minutes")[val]
               .agg(["mean", "std", "count"])
               .reset_index()
        )
        ax.errorbar(
            stats["time_minutes"], stats["mean"], yerr=stats["std"],
            marker="o", markersize=8, capsize=5, linewidth=2.2,
            color=color, label=person, alpha=0.85, zorder=2
        )

    ax.set_xticks(times)
    ax.set_xticklabels(
        [format_label_for_min(int(t), date_prefix) for t in times],
        rotation=45, ha="right", fontsize=11
    )
    ylabel = f"m/z {mz} peak area"
    if correction_pct > 0:
        ylabel += f"\n({correction_pct}% ambient corrected)"
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xlabel("Sample time", fontsize=14)
    title_prefix = 'Fast 1' if date_prefix == '08Oct' else 'Fast 2'
    ax.set_title(
        f"{title_prefix}: m/z {mz}", fontsize=18
    )
    ax.legend(loc="upper right", fontsize=15)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

    out = OUT_DIR / f"mz{mz}_timeseries_{date_prefix}_corr{correction_pct}pct.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_box(df: pd.DataFrame, mz: float, date_prefix: str,
             correction_pct: int = 0):
    val = "mz_corrected" if "mz_corrected" in df.columns else "mz_peak_area"
    df  = df.copy()
    df["time_minutes"] = df.apply(
        lambda r: time_to_minutes(r["day"], r["sample_time"]), axis=1
    )
    df = df[df["time_minutes"].notna()]
    if df.empty:
        return

    times   = sorted(df["time_minutes"].unique())
    persons = sorted(df["Person_sampled"].unique())
    fig, ax = plt.subplots(figsize=(14, 6))

    min_gap = min((times[i+1] - times[i] for i in range(len(times) - 1)),
                  default=120)
    box_w   = (min_gap * 0.8) / max(1, len(persons))

    for i, person in enumerate(persons):
        pdf     = df[df["Person_sampled"] == person]
        grouped = pdf.groupby("time_minutes")[val].apply(list).reset_index()
        pos     = [t + (i - (len(persons) - 1) / 2) * box_w
                   for t in grouped["time_minutes"]]
        bp      = ax.boxplot(grouped[val], positions=pos, widths=box_w * 0.9,
                             patch_artist=True, manage_ticks=False)
        color   = COLOR_MAP.get(person, "tab:green")
        for patch  in bp["boxes"]:    patch.set_facecolor(color);  patch.set_alpha(0.6)
        for median in bp["medians"]:  median.set_color("black");    median.set_linewidth(2)
        for w      in bp["whiskers"]: w.set_color(color)
        for c      in bp["caps"]:     c.set_color(color)
        ax.plot([], [], "s", color=color, alpha=0.6, markersize=10, label=person)

    ax.set_xticks(times)
    ax.set_xticklabels(
        [format_label_for_min(int(t), date_prefix) for t in times],
        rotation=45, ha="right", fontsize=9
    )
    ylabel = f"m/z {mz} peak area (middle 50% of breath)"
    if correction_pct > 0:
        ylabel += f"\n({correction_pct}% ambient corrected)"
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Sample time")
    ax.set_title(f"{date_prefix}: m/z {mz} ± {MZ_TOLERANCE} Da  —  box plots")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

    out = OUT_DIR / f"mz{mz}_box_{date_prefix}_corr{correction_pct}pct.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    mz_list:        List[float] = [59,  69, 105],
    correction_pct: List[int]   = [50,  67, 0],
):
    meta = load_meta()
    print(f"Loaded {len(meta)} breath events from metadata\n")

    for mz, corr_pct in zip(mz_list, correction_pct):
        print(f"=== m/z {mz}  (window ± {MZ_TOLERANCE} Da, correction {corr_pct}%) ===")

        for prefix in ["06Nov", "8Oct"]:
            print(f"  Prefix: {prefix}")
            df = extract_group(meta, mz, prefix)
            if df.empty:
                continue

            corrected = apply_ambient_correction(df, corr_pct / 100.0)

            csv_out = OUT_DIR / f"mz{mz}_{prefix}_corr{corr_pct}pct.csv"
            corrected.to_csv(csv_out, index=False)
            print(f"  CSV: {csv_out}  ({len(corrected)} rows)")

            plot_timeseries(corrected, mz, prefix, corr_pct)
            plot_box(corrected,        mz, prefix, corr_pct)

        print()


if __name__ == "__main__":
    main()