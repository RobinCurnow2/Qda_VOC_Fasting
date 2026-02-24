"""
07_pyopenms_pivot_binned_traces.py

Convert deconvolved long-format trace data into a PCA-ready wide matrix.

Two input modes are supported, detected automatically:

  MODE A — NOMINAL LABEL (output of 06_pyopenms_deconvolve_integrate.py)
    The input contains an `mz_nominal` column (e.g. "105.0") which was
    already snapped to a fixed grid inside script 06.  Pivoting is trivial:
    group by (breath × mz_nominal) and sum.  No consensus grid step is
    needed because the labels are already consistent across all breaths by
    construction.  This produces a dense matrix — every breath that detected
    any signal near a nominal mass contributes a value to that column.

  MODE B — FLOATING CENTROID (output of 06_pyopenms_binned_traces_v3.py)
    The input contains only `mz_centroid` (floating point).  The consensus
    m/z grid step (greedy nearest-neighbour clustering) is applied to align
    traces across breaths before pivoting.  See previous script history for
    details.

In both modes, the output is:
  1. all_traces_pivot.csv       : raw summed intensities per (breath × feature)
  2. all_traces_pivot_tic.csv   : TIC-normalised + outlier-clipped (for PCA)
  3. consensus_mz_grid.csv      : MODE B only — the inferred m/z grid

Recommended PCA input: all_traces_pivot_tic.csv
"""

import os
import numpy as np
import pandas as pd

BASE       = os.path.dirname(os.path.abspath(__file__))
OUT_SUBDIR = "files_deconvolved_and_integrated_pyopenms"
ALL_TRACES = os.path.join(BASE, OUT_SUBDIR, "all_traces_summary.csv")
ALL_TIC    = os.path.join(BASE, OUT_SUBDIR, "all_tic_summary.csv")
OUT_RAW    = os.path.join(BASE, OUT_SUBDIR, "all_traces_pivot.csv")
OUT_TIC    = os.path.join(BASE, OUT_SUBDIR, "all_traces_pivot_tic.csv")
OUT_GRID   = os.path.join(BASE, OUT_SUBDIR, "consensus_mz_grid.csv")

# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

# MODE B only: greedy clustering tolerance.
# Ignored when mz_nominal column is present.
MZ_ALIGN_TOLERANCE_DA = 0.3

# Minimum fraction of all breaths a feature must appear in to be kept.
# Raises this to trim noisy low-prevalence columns.
MIN_BREATH_FRACTION = 0.05

# Winsorise per-feature values beyond this many SDs after TIC normalisation.
# Set to np.inf to disable.
CLIP_SIGMA = 4.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prefix_from_name(name: str) -> str:
    if isinstance(name, str):
        if name.startswith("06Nov"):          return "06Nov"
        if name.startswith("8Oct"):           return "8Oct"
        if name.startswith("DSD_29Sept2025"): return "DSD"
    return "other"


def build_consensus_grid(mz_values: np.ndarray):
    """Greedy single-linkage clustering for MODE B."""
    sorted_mz = np.sort(mz_values)
    centres, counts = [], []
    for mz in sorted_mz:
        if not centres:
            centres.append(mz); counts.append(1); continue
        diffs   = np.abs(np.array(centres) - mz)
        nearest = int(np.argmin(diffs))
        if diffs[nearest] <= MZ_ALIGN_TOLERANCE_DA:
            n = counts[nearest]
            centres[nearest] = (centres[nearest] * n + mz) / (n + 1)
            counts[nearest]  = n + 1
        else:
            centres.append(mz); counts.append(1)
    return np.array(centres), np.array(counts)


def snap_to_grid(mz: float, grid: np.ndarray):
    diffs = np.abs(grid - mz)
    idx   = int(np.argmin(diffs))
    return float(grid[idx]) if diffs[idx] <= MZ_ALIGN_TOLERANCE_DA else None


def clip_outliers(df: pd.DataFrame, cols: list, sigma: float) -> pd.DataFrame:
    if not np.isfinite(sigma):
        return df
    for col in cols:
        vals = df[col].to_numpy(dtype=float)
        mu, sd = np.nanmean(vals), np.nanstd(vals)
        if sd > 0:
            df[col] = np.clip(vals, mu - sigma * sd, mu + sigma * sd)
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not os.path.exists(ALL_TRACES):
        raise FileNotFoundError(f"Missing input: {ALL_TRACES}")

    print("Loading trace data...")
    df = pd.read_csv(ALL_TRACES)
    df["breath_number"] = df["breath_number"].astype(int)
    df["name_prefix"]   = df["sample_name"].map(prefix_from_name)

    if "sample_date" not in df.columns:
        raise KeyError("'sample_date' missing — re-run 06_pyopenms_deconvolve_integrate.py")

    n_breaths = df.groupby(["sample_name", "breath_number"]).ngroups
    print(f"  {len(df):,} trace rows across {n_breaths} breaths")

    # ------------------------------------------------------------------
    # Detect input mode and assign the pivot column
    # ------------------------------------------------------------------
    use_nominal = "mz_nominal" in df.columns and df["mz_nominal"].notna().any()

    if use_nominal:
        # ---- MODE A: fixed nominal labels from new 06 script ----
        print("\nMode A: mz_nominal column detected — pivoting on fixed nominal labels.")
        print(f"  Unique nominal m/z labels in data: {df['mz_nominal'].nunique()}")

        df["pivot_col"] = df["mz_nominal"].astype(str)

        # Prevalence filter: drop labels not seen in enough breaths
        min_count    = max(1, int(np.ceil(MIN_BREATH_FRACTION * n_breaths)))
        label_counts = df.groupby("pivot_col")["breath_number"].count()
        keep_labels  = label_counts[label_counts >= min_count].index
        n_before     = df["pivot_col"].nunique()
        df           = df[df["pivot_col"].isin(keep_labels)].copy()
        print(f"  Prevalence filter (>={min_count} breaths): "
              f"{n_before} → {df['pivot_col'].nunique()} labels kept")

    else:
        # ---- MODE B: floating centroids from old v3 script ----
        print(f"\nMode B: no mz_nominal column — building consensus grid "
              f"(tolerance={MZ_ALIGN_TOLERANCE_DA} Da).")
        df["mz_centroid"] = df["mz_centroid"].astype(float)

        grid, grid_counts = build_consensus_grid(df["mz_centroid"].to_numpy())
        min_count   = max(1, int(np.ceil(MIN_BREATH_FRACTION * n_breaths)))
        keep_mask   = grid_counts >= min_count
        grid_kept   = grid[keep_mask]
        counts_kept = grid_counts[keep_mask]
        print(f"  Raw clusters : {len(grid)}")
        print(f"  After filter (>={min_count} breaths): {len(grid_kept)} features")

        pd.DataFrame({
            "consensus_mz":          np.round(grid_kept, 4),
            "n_traces_contributing": counts_kept,
        }).to_csv(OUT_GRID, index=False)
        print(f"  Saved grid : {OUT_GRID}")

        df["snapped"] = df["mz_centroid"].apply(lambda m: snap_to_grid(m, grid_kept))
        n_dropped     = df["snapped"].isna().sum()
        df            = df[df["snapped"].notna()].copy()
        df["pivot_col"] = df["snapped"].round(4).astype(str)
        print(f"  Dropped (no grid match): {n_dropped}")

    # ------------------------------------------------------------------
    # Pivot: rows = breaths, columns = m/z feature labels
    # ------------------------------------------------------------------
    print("\nPivoting...")
    idx_cols = ["sample_date", "sample_name", "breath_number", "Person_sampled"]

    pivot = (
        df.pivot_table(
            index=idx_cols,
            columns="pivot_col",
            values="sum_intensity",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )
    pivot.columns.name = None
    pivot["name_prefix"] = pivot["sample_name"].map(prefix_from_name)

    # Feature columns are everything that isn't a metadata column
    meta_set      = set(idx_cols) | {"name_prefix"}
    intensity_cols = [c for c in pivot.columns if c not in meta_set]

    # Sort feature columns numerically by the m/z value they encode
    def col_sort_key(c):
        try:    return float(c)
        except: return float("inf")
    intensity_cols = sorted(intensity_cols, key=col_sort_key)

    print(f"  Pivot shape: {pivot.shape}  ({len(intensity_cols)} m/z features)")

    pivot[idx_cols + ["name_prefix"] + intensity_cols].to_csv(OUT_RAW, index=False)
    print(f"Saved raw pivot: {OUT_RAW}")

    # ------------------------------------------------------------------
    # TIC normalisation + per-feature outlier clipping
    # ------------------------------------------------------------------
    if not os.path.exists(ALL_TIC):
        print("TIC file not found; skipping TIC-normalised output.")
        return

    tic = pd.read_csv(ALL_TIC)
    tic["breath_number"] = tic["breath_number"].astype(int)

    merged = pivot.merge(
        tic[["sample_name", "breath_number", "Person_sampled", "sum_tic", "trace_count"]],
        on=["sample_name", "breath_number", "Person_sampled"],
        how="left",
    )

    # TIC normalise: intensity / breath_tic so values are relative fractions
    denom = merged["sum_tic"].replace(0, np.nan)
    merged[intensity_cols] = merged[intensity_cols].div(denom, axis=0).fillna(0.0)

    if np.isfinite(CLIP_SIGMA):
        print(f"Clipping outliers beyond {CLIP_SIGMA} SDs per feature...")
        merged = clip_outliers(merged, intensity_cols, CLIP_SIGMA)

    out_cols = (["sample_date", "name_prefix", "sample_name", "breath_number",
                 "Person_sampled", "sum_tic", "trace_count"]
                + intensity_cols)
    ordered = merged[out_cols]
    ordered.to_csv(OUT_TIC, index=False)
    print(f"Saved TIC-normalised pivot: {OUT_TIC}  shape={ordered.shape}")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    tic_vals = ordered["sum_tic"]
    mu, sd   = tic_vals.mean(), tic_vals.std()
    print(f"\nBreath TIC summary:")
    print(f"  median={tic_vals.median():.2e}  mean={mu:.2e}  "
          f"min={tic_vals.min():.2e}  max={tic_vals.max():.2e}")

    # Sparsity report
    feat_matrix   = ordered[intensity_cols].to_numpy(dtype=float)
    nonzero_frac  = (feat_matrix > 0).mean()
    print(f"\nMatrix density: {nonzero_frac*100:.1f}% non-zero values "
          f"({feat_matrix.shape[0]} breaths × {feat_matrix.shape[1]} features)")

    # Flag TIC outlier breaths
    outliers = ordered[tic_vals > mu + CLIP_SIGMA * sd][
        ["sample_name", "breath_number", "Person_sampled", "sum_tic"]
    ]
    if not outliers.empty:
        print(f"\nBreaths with TIC > {CLIP_SIGMA}SD above mean (review these):")
        print(outliers.to_string(index=False))
    else:
        print("No TIC outlier breaths detected.")


if __name__ == "__main__":
    main()