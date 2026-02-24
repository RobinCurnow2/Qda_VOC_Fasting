"""
10_compare_morning.py

Pairwise Mann-Whitney U tests comparing m/z peak areas between volunteers,
restricted to morning samples from a specified date and day.

Default: morning of Day 1 (8th October, 8Oct files), sample_time <= 1200.

For each target m/z:
  - Extracts trapezoid-integrated peak area for every relevant breath
    (middle 50% of breath window, same as script 07)
  - Runs all pairwise Mann-Whitney U tests between volunteers present
  - Produces one figure per m/z:
      • Box plot per volunteer (with individual breath points overlaid)
      • Significance brackets with p-values / stars between each pair

Output: results_comparison/
  morning_mz{mz}.png
  morning_mz{mz}_data.csv
  morning_stats_summary.csv   (all p-values in one table)

Usage:
  conda run -n pyopenms_env python 10_compare_morning.py
"""

import os
from pathlib import Path
from itertools import combinations
from typing import List
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
import pyopenms as oms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE      = Path(os.path.dirname(os.path.abspath(__file__)))
MZML_DIR  = BASE / "files_MZml"
META_PATH = BASE / "breath_events_with_metadata.csv"
OUT_DIR   = BASE / "results_comparison"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Volunteers to include — others (ambient, unknown, etc.) are ignored.
VOLUNTEERS = ["Volunteer 1", "Volunteer 2", "ambient"] # "Volunteer 3" (volunteer 3 commuted by short walk on 2025-10-01, volunteer 2 biked on a busy road and volunteer had a short drive)

# Filter: which samples to include.
# FILTER_DATE   — ISO calendar date (yyyy-mm-dd) from the sample_date column
#                 in breath_events_with_metadata.csv.  For 8Oct Day 1 this is
#                 "2025-10-08"; for DSD files the date comes from the mzML
#                 acquisition timestamp written by script 01.
# MORNING_CUTOFF — upper bound on sample_time (HHMM integer).  For DSD files
#                  sample_time is now derived from the mzML timestamp by
#                  script 01, so this filter works identically for all prefixes.
FILTER_DATE    = "2025-11-07"   # calendar date to include
TIME_CUTOFF = 1900           # include sample_time <= this (HHMM, 1200 = noon)

# m/z values to compare — one figure per value
MZ_LIST = [105]

# Extraction window half-width in Da — matches scripts 07 and 09
MZ_TOLERANCE = 0.45

# Statistical test to use.
# True  → Wilcoxon signed-rank test (paired by sample_time; more powerful when
#          both volunteers were sampled at the same scheduled timepoints).
# False → Mann-Whitney U test (unpaired; use when timepoints don't match).
USE_PAIRED_TEST = True

# Significance thresholds for star annotation
STAR_THRESHOLDS = [
    (0.001, "***"),
    (0.01,  "**"),
    (0.05,  "*"),
    (1.0,   "ns"),
]

# Colours — must include all volunteers in VOLUNTEERS
COLOR_MAP = {
    "Volunteer 1": "tab:orange",
    "Volunteer 2": "tab:blue",
    "Volunteer 3": "tab:cyan",
    "ambient":     "tab:gray",
}


# ---------------------------------------------------------------------------
# mzML cache
# ---------------------------------------------------------------------------
_EXP_CACHE: dict[str, oms.MSExperiment] = {}

def _load_exp(path: Path) -> oms.MSExperiment:
    key = str(path)
    if key not in _EXP_CACHE:
        exp = oms.MSExperiment()
        oms.MzMLFile().load(key, exp)
        _EXP_CACHE[key] = exp
    return _EXP_CACHE[key]


# ---------------------------------------------------------------------------
# Peak area extraction (identical logic to script 07)
# ---------------------------------------------------------------------------

def extract_peak_area(mzml_path: Path, start_min: float, end_min: float,
                      mz_target: float, tol: float = MZ_TOLERANCE) -> float:
    """
    Trapezoid-integrated peak area for mz_target ± tol across the middle 50%
    of [start_min, end_min].  Returns 0.0 if no spectra fall in the window.
    Times in metadata are minutes; mzML RT is seconds.
    """
    start_sec = start_min * 60.0
    end_sec   = end_min   * 60.0
    dur       = end_sec - start_sec
    if dur <= 0:
        return 0.0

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

    if not rts:
        return 0.0
    rts  = np.array(rts)
    ints = np.array(ints)
    return float(np.trapezoid(ints, rts)) if len(rts) > 1 else float(ints[0])


# ---------------------------------------------------------------------------
# Data loading and filtering
# ---------------------------------------------------------------------------

def load_morning_data(meta: pd.DataFrame, mz: float) -> tuple:
    """
    Extract peak areas for all morning breaths from the target volunteers.
    Returns (DataFrame, date_desc_string) where date_desc is derived from
    the actual sample_date and sample_time values in the metadata.

    DataFrame columns: Person_sampled, mz_peak_area, sample_name,
                       breath_number, sample_time, flow_rate.
    """
    # Filter on calendar date + time-of-day + volunteer.
    # Using sample_date (ISO string) rather than prefix+day means this works
    # identically for 8Oct, 06Nov, and DSD files — as long as script 01 has
    # been run to populate sample_date and sample_time from the mzML timestamps.
    date_match  = meta["sample_date"].astype(str) == FILTER_DATE
    time_match  = pd.to_numeric(meta["sample_time"], errors="coerce") <= TIME_CUTOFF
    vol_match   = meta["Person_sampled"].isin(VOLUNTEERS)
    mask        = date_match & time_match & vol_match
    rows = meta[mask].copy()

    if rows.empty:
        print(f"  No metadata rows match filter for m/z {mz}")
        return pd.DataFrame(), ""

    # Build date description from actual metadata values
    # sample_date gives the calendar date; sample_time gives HHMM timepoints
    dates = rows["sample_date_parsed"].dropna()
    if not dates.empty:
        unique_dates = sorted(dates.dt.date.unique())
        date_str = ", ".join(d.strftime("%-d %b %Y") for d in unique_dates)
    else:
        date_str = FILTER_DATE

    times = rows["sample_time"].dropna().astype(int).unique()
    time_strs = []
    for t in sorted(times):
        hh, mm = divmod(t, 100)
        time_strs.append(f"{hh:02d}:{mm:02d}")
    time_str = ", ".join(time_strs) if time_strs else f"≤{TIME_CUTOFF}"

    date_desc = f"{date_str}  —  {time_str}"

    results = []
    for sample_name, grp in rows.groupby("sample_name"):
        mzml_path = MZML_DIR / f"{sample_name}.mzML"
        if not mzml_path.exists():
            print(f"  Missing mzML: {mzml_path} — skipping")
            continue
        for _, ev in grp.iterrows():
            if "mid_start_time" in ev.index and pd.notna(ev.get("mid_start_time")):
                s, e = float(ev["mid_start_time"]), float(ev["mid_end_time"])
            else:
                raw_s, raw_e = float(ev["start_time"]), float(ev["end_time"])
                dur = raw_e - raw_s
                s, e = raw_s + 0.25 * dur, raw_e - 0.25 * dur

            area = extract_peak_area(mzml_path, s, e, mz)
            results.append({
                "Person_sampled":  str(ev["Person_sampled"]).strip(),
                "mz_peak_area":    area,
                "sample_name":     sample_name,
                "breath_number":   int(ev["breath_number"]),
                "sample_time":     ev.get("sample_time"),
                "flow_rate":       ev.get("flow_rate"),
            })

    return pd.DataFrame(results), date_desc


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def stars(p: float) -> str:
    for threshold, label in STAR_THRESHOLDS:
        if p < threshold:
            return label
    return "ns"


def _paired_test(df: pd.DataFrame, va: str, vb: str) -> dict | None:
    """
    Wilcoxon signed-rank test pairing observations at the same sample_time.

    Only timepoints where BOTH volunteers have at least one breath are used.
    When a volunteer has multiple breaths at the same timepoint their median
    area is used as the single paired value for that timepoint, so the pairing
    is one representative value per volunteer per timepoint.

    Returns None if fewer than 3 paired timepoints are available (Wilcoxon
    requires n ≥ 3 to be meaningful; falls back to Mann-Whitney U with a
    warning).
    """
    df = df.copy()
    df["sample_time"] = pd.to_numeric(df["sample_time"], errors="coerce")

    # Median area per (volunteer, timepoint)
    pivot = (
        df[df["Person_sampled"].isin([va, vb])]
        .groupby(["Person_sampled", "sample_time"])["mz_peak_area"]
        .median()
        .unstack(level=0)   # columns = volunteer names
    )
    # Keep only timepoints where both volunteers are present
    paired = pivot[[va, vb]].dropna()
    n = len(paired)

    if n < 3:
        print(f"    Only {n} paired timepoint(s) for {va} vs {vb} — "
              f"falling back to Mann-Whitney U")
        a = df.loc[df["Person_sampled"] == va, "mz_peak_area"].values
        b = df.loc[df["Person_sampled"] == vb, "mz_peak_area"].values
        if len(a) < 2 or len(b) < 2:
            return None
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        return {"vol_a": va, "vol_b": vb, "stat": stat, "p": p,
                "stars": stars(p), "n_a": len(a), "n_b": len(b),
                "test": "Mann-Whitney U (unpaired fallback)",
                "n_pairs": n}

    stat, p = wilcoxon(paired[va].values, paired[vb].values,
                       alternative="two-sided")
    print(f"    Wilcoxon signed-rank: {n} paired timepoints, "
          f"W={stat:.1f}, p={p:.4f}")
    return {"vol_a": va, "vol_b": vb, "stat": stat, "p": p,
            "stars": stars(p), "n_a": n, "n_b": n,
            "test": "Wilcoxon signed-rank (paired by sample_time)",
            "n_pairs": n}


def run_statistical_test(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run pairwise statistical tests between all volunteers present in df.
    Uses Wilcoxon signed-rank (paired by sample_time) when USE_PAIRED_TEST=True,
    otherwise Mann-Whitney U (unpaired).
    """
    volunteers_present = [v for v in VOLUNTEERS if v in df["Person_sampled"].values]
    rows = []
    for va, vb in combinations(volunteers_present, 2):
        if USE_PAIRED_TEST:
            result = _paired_test(df, va, vb)
        else:
            a = df.loc[df["Person_sampled"] == va, "mz_peak_area"].values
            b = df.loc[df["Person_sampled"] == vb, "mz_peak_area"].values
            if len(a) < 2 or len(b) < 2:
                print(f"  Skipping {va} vs {vb}: insufficient observations")
                continue
            stat, p = mannwhitneyu(a, b, alternative="two-sided")
            result = {"vol_a": va, "vol_b": vb, "stat": stat, "p": p,
                      "stars": stars(p), "n_a": len(a), "n_b": len(b),
                      "test": "Mann-Whitney U (unpaired)", "n_pairs": None}
        if result:
            rows.append(result)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def significance_bracket(ax, x1: float, x2: float, y: float,
                          label: str, dy_bar: float = 0.015,
                          fontsize: int = 14):
    """Draw a significance bracket between x11 and x2 at height y."""
    yb = y + dy_bar           # top of vertical ticks
    ax.plot([x1, x1, x2, x2], [y, yb, yb, y],
            lw=1.2, color="black", clip_on=False)
    ax.text((x1 + x2) / 2, yb, label,
            ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold" if label != "ns" else "normal",
            color="black" if label != "ns" else "gray")


def plot_comparison(df: pd.DataFrame, stats: pd.DataFrame,
                    mz: float, out_path: Path, date_desc: str = ""):
    """
    Box plot + scatter overlay per volunteer, with significance brackets.
    """
    volunteers_present = [v for v in VOLUNTEERS if v in df["Person_sampled"].values]
    n_vols = len(volunteers_present)

    if n_vols == 0:
        print(f"  No volunteers to plot for m/z {mz}")
        return

    fig, ax = plt.subplots(figsize=(4 + 2 * n_vols, 6), dpi=150)

    positions = {v: i + 1 for i, v in enumerate(volunteers_present)}
    box_data  = [df.loc[df["Person_sampled"] == v, "mz_peak_area"].values
                 for v in volunteers_present]

    # --- Box plots ---
    bp = ax.boxplot(
        box_data,
        positions=list(range(1, n_vols + 1)),
        widths=0.45,
        patch_artist=True,
        manage_ticks=False,
        zorder=2,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=""),   # hide default outlier markers; we draw all points
    )
    for patch, vol in zip(bp["boxes"], volunteers_present):
        patch.set_facecolor(COLOR_MAP.get(vol, "tab:green"))
        patch.set_alpha(0.45)
        patch.set_linewidth(1.2)

    # --- Scatter overlay (individual breaths, jittered, labelled by sample_time) ---
    def fmt_time(t):
        hh, mm = divmod(int(t), 100)
        return f"{hh:02d}:{mm:02d}"

    rng = np.random.default_rng(42)
    for vol in volunteers_present:
        vdf    = df[df["Person_sampled"] == vol].copy()
        vdf["sample_time"] = pd.to_numeric(vdf["sample_time"], errors="coerce")
        x_base = positions[vol]
        jitter = rng.uniform(-0.15, 0.15, size=len(vdf))

        for j, (_, row) in enumerate(vdf.iterrows()):
            xj = x_base + jitter[j]
            yj = row["mz_peak_area"]
            ax.scatter(
                xj, yj,
                color=COLOR_MAP.get(vol, "tab:green"),
                marker="o",
                s=40, alpha=0.80, zorder=3, edgecolors="white", linewidths=0.5,
            )
            t = row["sample_time"]
            if pd.notna(t):
                ax.text(
                    xj, yj,
                    fmt_time(t),
                    fontsize=10, ha="center", va="bottom",
                    color="black", alpha=0.75,
                    zorder=4,
                )

    # --- Significance brackets ---
    if not stats.empty:
        # Stack brackets above the data range, one level per pair
        y_max = df["mz_peak_area"].max()
        y_range = y_max - df["mz_peak_area"].min()
        y_step  = y_range * 0.12   # vertical gap between stacked brackets
        bracket_base = y_max + y_range * 0.08

        for level, (_, row) in enumerate(stats.iterrows()):
            x1 = positions[row["vol_a"]]
            x2 = positions[row["vol_b"]]
            y  = bracket_base + level * y_step
            label = f"{row['stars']}" if row["stars"] == "ns" else row["stars"] 
            label += f" (p={row['p']:.3f})"
            significance_bracket(ax, x1, x2, y, label, dy_bar=y_range * 0.03)

        # Expand y-axis to accommodate brackets
        n_pairs = len(stats)
        ax.set_ylim(bottom=0,
                    top=bracket_base + n_pairs * y_step + y_range * 0.18)

    # --- Axes and labels ---
    ax.set_xticks(list(range(1, n_vols + 1)))
    ax.set_xticklabels(volunteers_present, fontsize=14)
    ax.set_xlim(0.4, n_vols + 0.6)
    ax.set_ylabel(f"m/z {mz} peak area  ", fontsize=16)
    ax.set_xlabel("Volunteer", fontsize=16)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Subtitle: what samples are shown — date_desc comes from metadata
    n_desc    = ", ".join(
        f"{v.replace('Volunteer ', 'V')} n={len(df[df['Person_sampled']==v])}"
        for v in volunteers_present
    )
    ax.set_title(
        f"m/z {mz}  —  Morning comparison\n{date_desc}   [{n_desc}]",
        fontsize=18,
    )

    # Legend: volunteer colour patches only (time shown as point labels)
    handles = [
        mpatches.Patch(color=COLOR_MAP.get(v, "gray"), alpha=0.6, label=v)
        for v in volunteers_present
    ]
    # ax.legend(handles=handles, loc=None, fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(mz_list: List[float] = MZ_LIST):
    if not META_PATH.exists():
        raise FileNotFoundError(f"Missing metadata: {META_PATH}")
    meta = pd.read_csv(META_PATH)
    meta["breath_number"] = pd.to_numeric(meta["breath_number"], errors="coerce")
    meta["day"]           = pd.to_numeric(meta["day"],           errors="coerce")
    meta["sample_time"]   = pd.to_numeric(meta["sample_time"],   errors="coerce")
    # sample_date is an ISO string (e.g. "2025-10-08") written by script 01
    # for all sample types including DSD (derived from mzML acquisition timestamp)
    if "true_sample_time" in meta.columns:
        meta["ts"] = pd.to_datetime(meta["true_sample_time"], errors="coerce", utc=True)
    else:
        meta["ts"] = pd.NaT
    if "sample_date" in meta.columns:
        meta["sample_date_parsed"] = pd.to_datetime(
            meta["sample_date"], errors="coerce"
        )
    else:
        meta["sample_date_parsed"] = pd.NaT

    # Summary table (all m/z, all pairs)
    all_stats = []

    for mz in mz_list:
        print(f"\n=== m/z {mz} ===")

        df, date_desc = load_morning_data(meta, mz)
        if df.empty:
            continue

        # Print per-volunteer counts
        for v in VOLUNTEERS:
            n = (df["Person_sampled"] == v).sum()
            if n > 0:
                print(f"  {v}: {n} breaths,  "
                      f"median={df.loc[df['Person_sampled']==v,'mz_peak_area'].median():.2e}")

        # Save raw data
        csv_out = OUT_DIR / f"morning_mz{mz}_data.csv"
        df.to_csv(csv_out, index=False)

        # Statistical test (paired or unpaired depending on USE_PAIRED_TEST)
        stats = run_statistical_test(df)
        if not stats.empty:
            print(stats[["vol_a", "vol_b", "stat", "p", "stars",
                          "n_a", "n_b", "test"]].to_string(index=False))
            stats["mz"] = mz
            all_stats.append(stats)

        # Plot
        plot_path = OUT_DIR / f"morning_mz{mz}_{FILTER_DATE}.png"
        plot_comparison(df, stats, mz, plot_path, date_desc=date_desc)

    # Save combined stats table
    if all_stats:
        summary = pd.concat(all_stats, ignore_index=True)
        summary = summary[["mz", "vol_a", "vol_b", "n_a", "n_b", "stat", "p", "stars", "test", "n_pairs"]]
        summary_path = OUT_DIR / "morning_stats_summary.csv"
        summary.to_csv(summary_path, index=False)
        print(f"\nStats summary saved: {summary_path}")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()