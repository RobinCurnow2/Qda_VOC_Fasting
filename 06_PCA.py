"""
08_pyopenms_pca_plots.py

PCA trajectory and loadings plots from TIC-normalised breath mass spec data.

Input:  files_deconvolved_and_integrated_pyopenms/all_traces_pivot_tic.csv
        files_processed_samples/breath_events_with_metadata.csv

Outputs per group set (date-based or prefix-based):
  - pca_scores_PC{a+1}_vs_PC{b+1}_{with|without}_ambient.png
      Trajectory plot for all PC pairings among PCs 1–4.
      Points coloured by person, connected in time order per person,
      alpha encodes time progression (light → dark = early → late).
      Marker shape encodes flow rate.

  - pca_loadings_PC{k+1}_ranked_{with|without}_ambient.png
      Bar chart of the top 30 m/z loadings for each PC, ordered by
      absolute loading magnitude (i.e. variance explained by that feature).
      One plot per PC, produced for PCs 1–4.
      Green = positive correlation, red = negative.

Run order:  06 → 07 → 08
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE       = os.path.dirname(os.path.abspath(__file__))
PIVOT_PATH = os.path.join(BASE, "files_deconvolved_and_integrated_pyopenms",
                          "all_traces_pivot_tic.csv")
META_PATH  = os.path.join(BASE, "breath_events_with_metadata.csv")

# ---------------------------------------------------------------------------
# Group definitions — add or remove entries to change which plots are made
# ---------------------------------------------------------------------------
DATE_SETS = [
    {"date": "2025-10-08", "label": "8Oct",  "outdir": os.path.join(BASE, "results_pca_8Oct")},
    {"date": "2025-10-09", "label": "9Oct",  "outdir": os.path.join(BASE, "results_pca_9Oct")},
    {"date": "2025-11-06", "label": "06Nov", "outdir": os.path.join(BASE, "results_pca_06Nov")},
    {"date": "2025-11-07", "label": "07Nov", "outdir": os.path.join(BASE, "results_pca_07Nov")},
]

PREFIX_SETS = [
    {"prefix": "8Oct",  "label": "Fast 1",      "outdir": os.path.join(BASE, "results_pca_FAST_1")},
    {"prefix": "06Nov", "label": "Fast 2",       "outdir": os.path.join(BASE, "results_pca_FAST_2")},
    {"prefix": "DSD",   "label": "DSD_prefix",   "outdir": os.path.join(BASE, "results_pca_DSD")},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _is_mz_col(name: str) -> bool:
    """True if column name is a float-parseable m/z feature label."""
    try:
        float(name)
        return True
    except Exception:
        return False


def standardize_matrix(X: np.ndarray) -> np.ndarray:
    """Z-score standardise columns; columns with zero std are left as zeros."""
    mean = np.nanmean(X, axis=0)
    std  = np.nanstd(X,  axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std


def pca_svd(X: np.ndarray):
    """
    Mean-centre columns then SVD.
    Returns:
      scores  — (n_samples, n_components)  PC scores
      Vt      — (n_components, n_features) loading vectors (rows = PCs)
      evr     — (n_components,)            explained variance ratio
    """
    Xc = X - np.nanmean(X, axis=0)
    Xc = np.nan_to_num(Xc, nan=0.0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores = U * S
    var    = S ** 2
    evr    = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    return scores, Vt, evr, S


def flow_rate_to_marker(val) -> str:
    try:
        fr = float(val)
    except Exception:
        return 'X'
    if fr <= 1.5: return 'o'
    if fr <= 2.5: return 's'
    if fr <= 3.5: return 'D'
    if fr <= 4.5: return '^'
    return 'o'


def time_alphas(times_series: pd.Series) -> np.ndarray:
    """
    Map a Series of datetimes to alpha values in [0.3, 1.0].
    Earlier times → more transparent.  All-NaT → 0.8 uniform.
    """
    if times_series.isnull().all():
        return np.full(len(times_series), 0.8)
    tmin   = times_series.min()
    deltas = (times_series - tmin).dt.total_seconds().fillna(0)
    maxd   = deltas.max()
    norm   = deltas / maxd if maxd > 0 else np.zeros(len(deltas))
    return (0.3 + 0.7 * norm).to_numpy()


def fmt_time(ts) -> str:
    """Format a pandas Timestamp to a readable label like '08:30'."""
    try:
        return pd.Timestamp(ts).strftime("%d%b %H:%M")
    except Exception:
        return "?"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pivot() -> pd.DataFrame:
    if not os.path.exists(PIVOT_PATH):
        raise FileNotFoundError(
            f"Missing pivot file: {PIVOT_PATH}\n"
            "Run 07_pyopenms_pivot_binned_traces.py first."
        )
    df = pd.read_csv(PIVOT_PATH)
    if "name_prefix" not in df.columns:
        df["name_prefix"] = df["sample_name"].str.split("_").str[0]
    n = sum(1 for c in df.columns if _is_mz_col(c))
    print(f"Loaded pivot: {len(df)} rows × {n} m/z features (TIC-normalised)")
    return df


def load_meta() -> pd.DataFrame:
    if not os.path.exists(META_PATH):
        raise FileNotFoundError(f"Missing metadata: {META_PATH}")
    m = pd.read_csv(META_PATH)
    m["breath_number"] = pd.to_numeric(m["breath_number"], errors="coerce")
    m["day"]         = pd.to_numeric(m["day"],         errors="coerce")
    m["sample_time"] = pd.to_numeric(m["sample_time"], errors="coerce")
    if "true_sample_time" in m.columns:
        m["ts"] = pd.to_datetime(m["true_sample_time"], errors="coerce", utc=True)
    else:
        m["ts"] = pd.NaT
    return m


# ---------------------------------------------------------------------------
# Core: prepare a PCA-ready DataFrame for a subset of the pivot
# ---------------------------------------------------------------------------

def prepare_group(df_subset: pd.DataFrame, meta: pd.DataFrame,
                  include_ambient: bool) -> pd.DataFrame | None:
    """
    Given a filtered slice of the pivot:
      1. Optionally drop ambient rows.
      2. Merge metadata (day, sample_time, flow_rate, ts).
      3. Group by (Person_sampled, day, sample_time) — one point per scheduled
         timepoint in the experiment (e.g. Day1-1030, Day1-1230 ...).
         Multiple breaths within the same timepoint are averaged.
      4. Sort by (Person_sampled, day, sample_time) and reset_index so that
         row i in the DataFrame aligns exactly with row i in the scores matrix.

    Returns (df_g, intensity_cols) or None if there is insufficient data.
    """
    df = df_subset.copy()
    df = df[(df["sum_tic"] > 0) & (df["trace_count"] > 0)]

    if not include_ambient:
        df = df[df["Person_sampled"].str.lower() != "ambient"]

    if df.empty:
        return None

    # Merge metadata — day, sample_time, flow_rate, ts (for sort fallback)
    merge_cols = ["sample_name", "breath_number", "Person_sampled"]
    meta_cols  = merge_cols + ["day", "sample_time", "flow_rate", "ts"]
    df = df.merge(
        meta[meta_cols].drop_duplicates(subset=merge_cols),
        on=merge_cols, how="left"
    )

    intensity_cols = [c for c in df.columns if _is_mz_col(c)]
    if len(intensity_cols) < 2:
        return None

    # Group by scheduled timepoint: (Person, day, sample_time).
    # This gives exactly one PCA point per experimental timepoint per person,
    # matching the metadata structure (6 points for Fast 1, 10 for Fast 2).
    # Breaths within the same timepoint are averaged across intensity features.
    # Where day/sample_time are missing (DSD files), fall back to ts.
    has_day_time = df["day"].notna() & df["sample_time"].notna()

    if has_day_time.any():
        group_keys = ["Person_sampled", "day", "sample_time"]
    else:
        # Fallback for datasets without day/sample_time metadata
        group_keys = ["Person_sampled", "ts"]

    agg = {col: "mean" for col in intensity_cols}
    agg["flow_rate"] = "first"
    agg["ts"]        = "first"   # keep one ts per group for sort fallback

    df_g = (
        df.groupby(group_keys, as_index=False, sort=False)
          .agg(agg)
          .sort_values(group_keys)
          .reset_index(drop=True)  # row i here = row i in scores matrix
    )

    if len(df_g) < 2:
        return None

    return df_g, intensity_cols, group_keys


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

CMAP = plt.get_cmap("tab10")


def build_style(df_g: pd.DataFrame, group_keys: list) -> dict:
    """
    Build all per-row styling arrays from the grouped DataFrame.
    Because df_g has been reset_index'd, row i here = row i in the scores matrix.

    Labels use day+sample_time when available (e.g. "D1 11:00"), falling back
    to the formatted acquisition timestamp for datasets without that metadata.
    Alpha encodes progression along the sort order (early → transparent).
    """
    persons        = df_g["Person_sampled"].astype(str).values
    unique_persons = sorted(pd.unique(persons))
    color_map      = {p: CMAP(i % 10) for i, p in enumerate(unique_persons)}
    colors         = [color_map[p] for p in persons]
    markers        = [flow_rate_to_marker(fr) for fr in df_g["flow_rate"]]

    # Alpha: encode progression within each person's timepoints.
    # Compute rank within person rather than global time so each person's
    # trajectory goes from light to dark independently.
    alphas = np.full(len(df_g), 0.7)
    for p in unique_persons:
        mask = persons == p
        n    = mask.sum()
        if n > 1:
            ranks = np.arange(n) / (n - 1)          # 0 → 1
            alphas[mask] = 0.3 + 0.7 * ranks

    # Point labels: "D{day} {HH:MM}" when day+sample_time are present,
    # otherwise formatted acquisition timestamp.
    if "day" in df_g.columns and "sample_time" in df_g.columns             and df_g["day"].notna().any():
        def fmt_label(row):
            d  = row["day"]
            st = row["sample_time"]
            try:
                d  = int(d)
                st = int(st)
                hh, mm = divmod(st, 100)
                return f"D{d} {hh:02d}:{mm:02d}"
            except Exception:
                return fmt_time(row.get("ts"))
        point_labels = [fmt_label(df_g.iloc[i]) for i in range(len(df_g))]
    else:
        point_labels = [fmt_time(t) for t in df_g["ts"]]

    return {
        "persons":        persons,
        "unique_persons": unique_persons,
        "color_map":      color_map,
        "colors":         colors,
        "markers":        markers,
        "alphas":         alphas,
        "point_labels":   point_labels,
    }


def draw_trajectory_plot(ax, pcx, pcy, style: dict,
                         xlabel: str, ylabel: str, title: str):
    """
    Draw a single trajectory scatter plot on ax.
    Trajectory lines connect time-ordered points per person.
    Points are coloured by person, alpha by time, marker by flow rate.
    """
    persons        = style["persons"]
    unique_persons = style["unique_persons"]
    color_map      = style["color_map"]
    colors         = style["colors"]
    markers        = style["markers"]
    alphas         = style["alphas"]
    point_labels   = style["point_labels"]

    # Draw trajectory lines first (zorder=1), then points on top (zorder=2)
    for p in unique_persons:
        mask = persons == p
        px, py = pcx[mask], pcy[mask]
        if len(px) < 2:
            continue
        ax.plot(px, py, color=color_map[p], alpha=0.35,
                linestyle="-", linewidth=1.2, zorder=1)
        # Arrow at the midpoint to show time direction
        mid = len(px) // 2
        if mid > 0:
            ax.annotate(
                "", xy=(px[mid], py[mid]),
                xytext=(px[mid - 1], py[mid - 1]),
                arrowprops=dict(arrowstyle="->", color=color_map[p],
                                lw=1.2, alpha=0.5),
                zorder=1,
            )

    # Scatter points
    for i in range(len(pcx)):
        ax.scatter(pcx[i], pcy[i],
                   c=[colors[i]], marker=markers[i],
                   alpha=alphas[i], edgecolor="k",
                   linewidth=0.5, s=60, zorder=2)

    # Annotate with timestamps
    for i, lbl in enumerate(point_labels):
        ax.annotate(lbl, (pcx[i], pcy[i]),
                fontsize=10, alpha=0.75,
                xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=18)

    # Legend: person colours
    handles = [
        Line2D([0], [0], marker="o", color="w", label=p,
               markerfacecolor=color_map[p], markeredgecolor="k", markersize=8)
        for p in unique_persons
    ]
    handles += [
        Line2D([0], [0], color="gray", alpha=0.5, label="Time trajectory"),
        Line2D([0], [0], marker="o", color="w", alpha=0.3,
               markerfacecolor="gray", label="Early", markersize=6),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="gray", label="Late", markersize=9),
    ]
    ax.legend(handles=handles, title="Person / Time",
              loc="best", frameon=True, fontsize=14)


def draw_loadings_plot(ax, comp: np.ndarray, intensity_cols: list,
                       pc_num: int, evr_pct: float, title_suffix: str):
    """
    Bar chart of the top 30 m/z features by absolute loading for one PC.
    Bars are sorted descending by |loading| (left = most influential).
    Green = positive, red = negative.
    """
    mz_vals = np.array([float(c) for c in intensity_cols])
    top_idx = np.argsort(np.abs(comp))[-30:][::-1]   # descending |loading|

    bar_colors = ["#2ca02c" if comp[i] > 0 else "#d62728" for i in top_idx]
    bars = ax.bar(range(len(top_idx)), comp[top_idx],
                  color=bar_colors, edgecolor="black", linewidth=0.4)

    ax.set_xticks(range(len(top_idx)))
    ax.set_xticklabels([f"{mz_vals[i]:.1f}" for i in top_idx],
                       rotation=90, fontsize=12)

    # Annotate top-10 values with their m/z label above/below the bar
    for j in range(min(10, len(top_idx))):
        h = bars[j].get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 0.004 if h >= 0 else -0.004
        ax.text(bars[j].get_x() + bars[j].get_width() / 2,
                h + offset,
                f"{mz_vals[top_idx[j]]:.1f}",
                ha="center", va=va, fontsize=8,
                fontweight="bold", color="navy")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("m/z (ranked by |loading|)", fontsize=14)
    ax.set_ylabel(f"PC{pc_num} loading", fontsize=14)
    ax.set_title(
        f"PC{pc_num} Loadings ({evr_pct:.1f}% var) — {title_suffix}", fontsize=18
    )
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    legend_handles = [
        Line2D([0], [0], color="#2ca02c", lw=4, label="Positive loading"),
        Line2D([0], [0], color="#d62728", lw=4, label="Negative loading"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=14)


def draw_biplot(
    ax,
    pcx,
    pcy,
    loadings_x,
    loadings_y,
    feature_names,
    style,
    singular_values,
    pc_indices,
    xlabel="PC1",
    ylabel="PC2",
    title="PCA Biplot (Top 20 Influential Parameters)",
    top_n=20
):
    """
    PCA biplot with:
    - Full trajectory plot formatting (via draw_trajectory_plot)
    - Properly scaled loading vectors (Gabriel scaling)
    - Top_n most influential variables
    """

    # --------------------------------------------------
    # 1. Draw standard trajectory plot FIRST
    # --------------------------------------------------
    draw_trajectory_plot(
        ax,
        pcx,
        pcy,
        style,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title
    )

    # --------------------------------------------------
    # 2. Determine most influential variables
    # --------------------------------------------------
    magnitude = np.sqrt(loadings_x**2 + loadings_y**2)
    top_idx = np.argsort(magnitude)[-top_n:]

    idx_59 = feature_names.index("59.0") if "59.0" in feature_names else None # highlight m/z 59.0 if present (common breath metabolite)

    # --------------------------------------------------
    # 3. Proper PCA scaling (Gabriel biplot)
    # --------------------------------------------------
    a, b = pc_indices

    scaled_x = loadings_x * singular_values[a]
    scaled_y = loadings_y * singular_values[b]

    # --------------------------------------------------
    # 4. Draw loading vectors
    # --------------------------------------------------
    for i in top_idx:
        if idx_59 is not None and i == idx_59:
            continue  # skip m/z 59.0 here, we'll draw it specially below
        ax.arrow(
            0,
            0,
            scaled_x[i],
            scaled_y[i],
            head_width=0.05 * max(np.std(pcx), np.std(pcy)),
            linewidth=1,
            length_includes_head=True,
            zorder=5
        )

        ax.text(
            scaled_x[i] * 1.08,
            scaled_y[i] * 1.08,
            feature_names[i],
            fontsize=8,
            zorder=6
        )

    if idx_59 is not None:
        ax.arrow(
            0,
            0,
            scaled_x[idx_59],
            scaled_y[idx_59],
            head_width=0.07 * max(np.std(pcx), np.std(pcy)),
            linewidth=2,
            length_includes_head=True,
            color="red",
            zorder=5        
        )

        ax.text(
            scaled_x[idx_59] * 1.15,
            scaled_y[idx_59] * 1.15,
            feature_names[idx_59],
            fontsize=9,
            fontweight="bold",
            color="darkblue",
            zorder=7
        )

    # Keep geometry correct
    ax.set_aspect("equal", adjustable="box")


# ---------------------------------------------------------------------------
# Main plotting function (shared by date and prefix modes)
# ---------------------------------------------------------------------------

def run_pca_plots(df_g: pd.DataFrame, intensity_cols: list,
                  group_label: str, ambient_label: str, outdir: str,
                  group_keys: list):
    """
    Given a clean, sorted, reset-indexed grouped DataFrame and its intensity
    columns, run PCA and save all trajectory + loadings plots.

    group_label   — e.g. "Fast 1" or "8Oct"
    ambient_label — "with_ambient" or "without_ambient"
    group_keys    — columns used for grouping (passed through to build_style)
    """
    ensure_dir(outdir)
    tag = ambient_label   # used in filenames

    X  = df_g[intensity_cols].to_numpy(dtype=float)
    Xs = standardize_matrix(X)
    scores, Vt, evr, S = pca_svd(Xs)

    n_pcs = min(4, scores.shape[1])
    style = build_style(df_g, group_keys)

    # --- Trajectory plots: all pairings among PCs 1..n_pcs ---
    pairings = [(a, b) for a in range(n_pcs) for b in range(a + 1, n_pcs)]
    for a, b in pairings:
        pcx = scores[:, a]
        pcy = scores[:, b]

        # -----------------------
        # 1. Standard trajectory plot
        # -----------------------
        fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
        draw_trajectory_plot(
            ax, pcx, pcy, style,
            xlabel=f"PC{a+1} ({evr[a]*100:.1f}% var)",
            ylabel=f"PC{b+1} ({evr[b]*100:.1f}% var)",
            title=f"{group_label} — PC{a+1} vs PC{b+1} ({ambient_label})"
        )
        fig.tight_layout()
        path = os.path.join(outdir, f"pca_scores_PC{a+1}_vs_PC{b+1}_{tag}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")

        # -----------------------
        # 2. BIPLOT (top 20 influential variables)
        # -----------------------
        fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

        draw_biplot(
            ax,
            pcx,
            pcy,
            Vt[a, :],
            Vt[b, :],
            intensity_cols,
            style,
            singular_values=S,
            pc_indices=(a, b),
            xlabel=f"PC{a+1} ({evr[a]*100:.1f}% var)",
            ylabel=f"PC{b+1} ({evr[b]*100:.1f}% var)",
            title=f"{group_label} — Biplot PC{a+1} vs PC{b+1}"
        )

        fig.tight_layout()
        path = os.path.join(outdir, f"pca_biplot_PC{a+1}_vs_PC{b+1}_{tag}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")

    # --- Loadings plots: one per PC, ordered by variance explained ---
    # Sort PCs by explained variance descending (they already come out this way
    # from SVD, but make it explicit so the file numbering is unambiguous)
    pc_order = np.argsort(evr)[::-1][:n_pcs]
    for rank, k in enumerate(pc_order):
        fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
        draw_loadings_plot(
            ax, Vt[k, :], intensity_cols,
            pc_num=k + 1,
            evr_pct=evr[k] * 100,
            title_suffix=f"{group_label} ({ambient_label})"
        )
        fig.tight_layout()
        path = os.path.join(outdir,
                            f"pca_loadings_PC{k+1}_rank{rank+1}_{tag}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")



# ---------------------------------------------------------------------------
# Per-date and per-prefix entry points
# ---------------------------------------------------------------------------

def plot_by_date(df: pd.DataFrame, meta: pd.DataFrame,
                 date_str: str, date_label: str, outdir: str):
    sub = df[df["sample_date"].astype(str) == date_str]
    if sub.empty:
        print(f"  No data for date {date_str}; skipping.")
        return

    for include_ambient in (True, False):
        amb_label = "with_ambient" if include_ambient else "without_ambient"
        result = prepare_group(sub, meta, include_ambient)
        if result is None:
            print(f"  Insufficient data for {date_label} ({amb_label}); skipping.")
            continue
        df_g, intensity_cols, group_keys = result
        sub_outdir = os.path.join(outdir, amb_label)
        print(f"\n{date_label} ({amb_label}): {len(df_g)} timepoints, "
              f"{len(intensity_cols)} features → {sub_outdir}")
        run_pca_plots(df_g, intensity_cols, date_label, amb_label, sub_outdir,
                      group_keys)


def plot_by_prefix(df: pd.DataFrame, meta: pd.DataFrame,
                   prefix: str, prefix_label: str, outdir: str):
    sub = df[df["name_prefix"].astype(str) == prefix]
    if sub.empty:
        print(f"  No data for prefix {prefix}; skipping.")
        return

    for include_ambient in (True, False):
        amb_label = "with_ambient" if include_ambient else "without_ambient"
        result = prepare_group(sub, meta, include_ambient)
        if result is None:
            print(f"  Insufficient data for {prefix_label} ({amb_label}); skipping.")
            continue
        df_g, intensity_cols, group_keys = result
        sub_outdir = os.path.join(outdir, amb_label)
        print(f"\n{prefix_label} ({amb_label}): {len(df_g)} timepoints, "
              f"{len(intensity_cols)} features → {sub_outdir}")
        run_pca_plots(df_g, intensity_cols, prefix_label, amb_label, sub_outdir,
                      group_keys)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df   = load_pivot()
    meta = load_meta()

    # Date-based plots
    '''present_dates = set(df["sample_date"].astype(str).unique())
    for s in DATE_SETS:
        if s["date"] not in present_dates:
            print(f"Note: date {s['date']} not in data; skipping.")
            continue
        print(f"\n=== Date set: {s['label']} ===")
        plot_by_date(df, meta, s["date"], s["label"], s["outdir"])'''

    # Prefix-based plots
    for s in PREFIX_SETS:
        print(f"\n=== Prefix set: {s['label']} ===")
        plot_by_prefix(df, meta, s["prefix"], s["label"], s["outdir"])


if __name__ == "__main__":
    main()