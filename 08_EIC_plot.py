"""
09_plot_eic.py

Plot the Extracted Ion Chromatogram (EIC) for one or more target m/z values,
one figure per sample file, with breath/ambient event windows overlaid.

Useful for:
  - Verifying that a peak (e.g. m/z 59) is being detected in every breath
  - Checking whether the breath windows correctly capture the signal
  - Inspecting scan-to-scan m/z drift (the EIC window covers ± MZ_TOLERANCE)
  - Diagnosing missed traces or incorrect bin assignments

Each figure shows:
  - EIC intensity vs retention time (seconds) for the full run
  - Shaded rectangles for each breath/ambient event window
    (full window in light colour, middle 50% in darker colour)
  - Colour-coded by Person_sampled
  - Breath number labelled at the peak of each window

Output: results_eic/eic_mz{target}_{sample_name}.png

Usage:
  conda run -n pyopenms_env python 09_plot_eic.py
"""

import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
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
OUT_DIR   = BASE / "results_eic"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters — edit these to change which ions are plotted
# ---------------------------------------------------------------------------

# Target m/z values to plot.  One output figure per (sample, target_mz).
TARGET_MZ_LIST = [59.0]

# Half-width of the extraction window in Da.
# Should be wide enough to catch QDa drift (±0.3 Da typical) but narrow
# enough to exclude adjacent nominal masses.
# 0.45 Da means we extract [mz - 0.45, mz + 0.45], a 0.9 Da window.
MZ_TOLERANCE = 0.45

# Colour map for persons — extend as needed
PERSON_COLORS = {
    "Volunteer 1": "tab:orange",
    "Volunteer 2": "tab:blue",
    "Volunteer 3": "tab:cyan",
    "ambient":     "gray",
}
DEFAULT_COLOR = "tab:green"


# ---------------------------------------------------------------------------
# EIC extraction from mzML
# ---------------------------------------------------------------------------

def extract_eic(mzml_path: Path, mz_target: float,
                tol: float = MZ_TOLERANCE) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the ion chromatogram for mz_target ± tol from an mzML file.

    Returns (rt_seconds, intensity) arrays, one point per spectrum.
    Intensity is the summed signal within the m/z window; zero if no peaks
    fall within the window for that scan.
    """
    exp = oms.MSExperiment()
    oms.MzMLFile().load(str(mzml_path), exp)

    lo  = mz_target - tol
    hi  = mz_target + tol
    rts, ints = [], []

    for spec in exp:
        mzs, intensities = spec.get_peaks()
        mask = (mzs >= lo) & (mzs <= hi)
        rts.append(spec.getRT())
        ints.append(float(intensities[mask].sum()) if mask.any() else 0.0)

    return np.array(rts), np.array(ints)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def person_color(person: str) -> str:
    return PERSON_COLORS.get(str(person), DEFAULT_COLOR)


def plot_eic_for_sample(sample_name: str, mz_target: float,
                        rts: np.ndarray, ints: np.ndarray,
                        events: pd.DataFrame):
    """
    Draw the EIC for one sample with breath windows overlaid.

    events must have columns:
      breath_number, Person_sampled,
      start_time (minutes), end_time (minutes),
      mid_start_time (minutes), mid_end_time (minutes)   [optional]
    """
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)

    # --- EIC line ---
    ax.plot(rts, ints, color="black", linewidth=0.8, zorder=3, label="EIC")
    ax.fill_between(rts, ints, alpha=0.15, color="black", zorder=2)

    # --- Breath windows ---
    ymax = ints.max() if ints.max() > 0 else 1.0
    seen_persons = set()

    for _, ev in events.iterrows():
        person  = str(ev["Person_sampled"])
        color   = person_color(person)
        bnum    = int(ev["breath_number"])

        # Full window (start_time / end_time) — times are in minutes
        t0_sec = float(ev["start_time"]) * 60.0
        t1_sec = float(ev["end_time"])   * 60.0

        ax.axvspan(t0_sec, t1_sec, alpha=0.10, color=color, zorder=1)

        # Middle 50% window — darker shade if columns are present
        if "mid_start_time" in ev.index and pd.notna(ev["mid_start_time"]):
            m0 = float(ev["mid_start_time"]) * 60.0
            m1 = float(ev["mid_end_time"])   * 60.0
            ax.axvspan(m0, m1, alpha=0.20, color=color, zorder=1)

        # Label at the top of the window with breath number
        label_rt = (t0_sec + t1_sec) / 2.0
        ax.text(label_rt, ymax * 1.02, str(bnum),
                ha="center", va="bottom", fontsize=6,
                color=color, fontweight="bold")

        seen_persons.add(person)

    # --- Legend ---
    handles = [
        mpatches.Patch(color=person_color(p), alpha=0.5, label=p)
        for p in sorted(seen_persons)
    ]
    handles.append(plt.Line2D([0], [0], color="black", lw=1, label="EIC"))
    ax.legend(handles=handles, loc="upper right", fontsize="small", frameon=True)

    # --- Axes ---
    ax.set_xlabel("Retention time (s)", fontsize=11)
    ax.set_ylabel(f"Intensity  (m/z {mz_target} ± {MZ_TOLERANCE} Da)", fontsize=11)
    ax.set_title(f"EIC  m/z {mz_target}  —  {sample_name}", fontsize=13)
    ax.set_xlim(rts[0], rts[-1])
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fname = OUT_DIR / f"eic_mz{mz_target}_{sample_name}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Load metadata
    if not META_PATH.exists():
        raise FileNotFoundError(f"Missing metadata: {META_PATH}")
    meta = pd.read_csv(META_PATH)

    # Find all mzML files
    mzml_files = sorted(MZML_DIR.glob("*.mzML"))
    if not mzml_files:
        raise FileNotFoundError(f"No mzML files found in {MZML_DIR}/")

    print(f"Found {len(mzml_files)} mzML files")
    print(f"Target m/z: {TARGET_MZ_LIST}  (window ± {MZ_TOLERANCE} Da)\n")

    for mzml_path in mzml_files:
        sample_name = mzml_path.stem
        events = meta[meta["sample_name"] == sample_name].copy()

        if events.empty:
            print(f"  {sample_name}: no breath events in metadata — skipping")
            continue

        print(f"{sample_name}  ({len(events)} events)")

        for mz_target in TARGET_MZ_LIST:
            rts, ints = extract_eic(mzml_path, mz_target)
            if ints.max() == 0:
                print(f"  m/z {mz_target}: no signal detected across whole run")
                continue

            n_nonzero = (ints > 0).sum()
            print(f"  m/z {mz_target}: {n_nonzero}/{len(rts)} scans with signal, "
                  f"max={ints.max():.2e}")

            plot_eic_for_sample(sample_name, mz_target, rts, ints, events)


if __name__ == "__main__":
    main()