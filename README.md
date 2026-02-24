# Breath Mass Spectrometry Analysis

Analysis pipeline for real-time breath volatile organic compound (VOC) profiling
using a Waters QDa single-quadrupole mass spectrometer coupled to a SICRIT ion
source. Breath events are detected from the Total Ion Chromatogram (TIC),
integrated per breath window, and analysed by PCA and statistical comparison
between volunteers.

---

## Study design

Samples were collected across two fasting protocols (8 October and 6 November
2025) and a set of preliminary/test sessions (DSD, 29 September 2025). Each
mzML file contains multiple breath events interleaved with ambient air
measurements from the same session. Volunteers are anonymised as Volunteer 1,
2, and 3.

---

## Repository structure

```
.
├── sample_record.csv                          # Ground-truth sample metadata
│                                              # (volunteer, timepoint, flow rate, breath hold)
├── files_processed_samples/
│   └── breath_events_with_metadata.csv        # Detected breath windows + metadata
│                                              # (committed — contains manual overrides)
│
├── 01_generate_metadata.py                    # ① Generate breath event metadata
├── 06_pyopenms_deconvolve_integrate.py        # ② MTD + EPD peak integration
├── 07_pyopenms_pivot_binned_traces.py         # ③ Long → wide pivot for PCA
├── 08_pyopenms_pca_plots.py                   # ④ PCA trajectory + loadings plots
│
├── 07_timeseries_by_mz.py                     # Single-ion timeseries plots
├── 09_plot_eic.py                             # Extracted ion chromatogram plots
├── 09b_diagnose_threshold.py                  # MTD threshold diagnostic tool
├── 09_MWU_compare.py                          # Between-volunteer statistical comparison
│
├── environment.yml                            # Conda environment definition
└── .gitignore
```

Raw mzML files are **not** stored in this repository due to their size (~5 MB
each). Store them in `files_MZml/` locally — see [Data](#data) below.

---

## Setup

### 1. Install the conda environment

```bash
conda env create -f environment.yml
conda activate pyopenms_env
```

### 2. Obtain the raw data

Place mzML files in `files_MZml/`. The expected naming conventions are:

| Prefix | Session | Dates |
|--------|---------|-------|
| `8Oct_001` – `8Oct_008` | Fast 1 | 8–9 October 2025 |
| `06Nov_*` | Fast 2 | 6–7 November 2025 |
| `DSD_29Sept2025_*` | Preliminary tests | 29 September – 1 October 2025 |

---

## Pipeline

Run scripts in numbered order. Each script reads from the output of the
previous one.

### ① `01_generate_metadata.py`

Reads every mzML file, extracts the TIC, detects breath events by peak-finding
on the smoothed TIC signal, and joins volunteer/timepoint information from
`sample_record.csv`. Manual overrides for samples where auto-detection fails
are defined at the top of the script.

```bash
python 01_generate_metadata.py
```

**Output:** `files_processed_samples/breath_events_with_metadata.csv`

Key columns: `sample_name`, `breath_number`, `Person_sampled`, `start_time`,
`end_time`, `mid_start_time`, `mid_end_time`, `sample_date`, `sample_time`,
`true_sample_time`.

> **Note:** `mid_start_time` / `mid_end_time` are the middle 50% of each
> breath window, used by all downstream scripts to avoid the dead-volume flush
> at the start and signal tail at the end of each exhalation.

---

### ② `06_pyopenms_deconvolve_integrate.py`

For each breath/ambient window, crops the mzML to the middle 50% of the window
and runs PyOpenMS `MassTraceDetection` + `ElutionPeakDetection` to deconvolve
and integrate chromatographic peaks. Each trace is assigned a nominal m/z label
(rounded to the nearest 0.5 Da) for consistent cross-breath alignment.

```bash
conda run -n pyopenms_env python 06_pyopenms_deconvolve_integrate.py
```

**Key parameters** (edit at the top of the script):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MTD_NOISE_THRESHOLD` | 500 | Minimum intensity for MTD trace formation |
| `MTD_MASS_ERROR_PPM` | 1000 | m/z tolerance within a trace (~0.15 Da at m/z 150) |
| `LABEL_STEP` | 0.5 | Nominal m/z bin width in Da |
| `CUSTOM_LABELS` | `{"59.0": (58.5, 59.5)}` | Per-ion window overrides for QDa drift |

**Output:** `files_deconvolved_and_integrated_pyopenms/`
- `all_traces_summary.csv` — one row per detected trace per breath
- `all_tic_summary.csv` — TIC per breath

---

### ③ `07_pyopenms_pivot_binned_traces.py`

Converts the long-format trace summary into a wide matrix (breaths × m/z
features) ready for PCA. Applies TIC normalisation and outlier clipping.

```bash
conda run -n pyopenms_env python 07_pyopenms_pivot_binned_traces.py
```

**Output:** `files_deconvolved_and_integrated_pyopenms/`
- `all_traces_pivot.csv` — raw summed intensities
- `all_traces_pivot_tic.csv` — TIC-normalised + clipped (used for PCA)

---

### ④ `08_pyopenms_pca_plots.py`

Loads the TIC-normalised pivot matrix, applies z-score standardisation, runs
PCA, and produces trajectory plots (coloured by volunteer, connected in time
order) and loadings bar charts for PCs 1–4.

```bash
conda run -n pyopenms_env python 08_pyopenms_pca_plots.py
```

**Output:** `results_pca_*/with_ambient/` and `results_pca_*/without_ambient/`
- `pca_scores_PC1_vs_PC2_*.png` — trajectory plots for all PC pairs
- `pca_loadings_PC*_rank*_*.png` — top 30 feature loadings per PC

---

## Additional scripts

### `07_timeseries_by_mz.py` — Single-ion timeseries

Plots mean ± SD peak area for selected m/z values over time across all
scheduled sampling timepoints. Reads directly from mzML files (same trapezoid
integration as the EIC) rather than the script 06 output, guaranteeing a value
for every breath regardless of MTD detection.

```bash
conda run -n pyopenms_env python 07_timeseries_by_mz.py
```

Edit `MZ_LIST` and `correction_pct` at the top of the script to change which
ions are plotted and whether ambient correction is applied.

---

### `09_plot_eic.py` — Extracted ion chromatograms

Plots the raw EIC for one or more m/z values across each sample file, with
breath event windows overlaid. Useful for verifying that a peak is being
captured correctly and for diagnosing missed MTD detections.

```bash
conda run -n pyopenms_env python 09_plot_eic.py
```

Edit `TARGET_MZ_LIST` at the top of the script.

---

### `09b_diagnose_threshold.py` — MTD threshold diagnostic

Measures the actual raw signal level of a target m/z within every breath
window and reports what detection rate would be achieved at a range of
`MTD_NOISE_THRESHOLD` values. Run this before adjusting the threshold in
script 06.

```bash
conda run -n pyopenms_env python 09b_diagnose_threshold.py
```

---

### `09_MWU_compare.py` — Between-volunteer statistical comparison

Compares m/z peak areas between volunteers for a specified date and time window
using a Wilcoxon signed-rank test (paired by mzML file) or Mann-Whitney U test
(unpaired fallback). Produces box plots with individual breath points labelled
by collection time and significance brackets.

```bash
conda run -n pyopenms_env python 09_MWU_compare.py
```

**Key parameters:**

| Parameter | Description |
|-----------|-------------|
| `FILTER_DATE` | ISO date string to select samples (e.g. `"2025-10-08"`) |
| `TIME_CUTOFF` | Upper bound on collection time as HHMM integer (e.g. `1200`) |
| `MZ_LIST` | List of m/z values to compare |
| `USE_PAIRED_TEST` | `True` for Wilcoxon signed-rank, `False` for Mann-Whitney U |

**Output:** `results_comparison/`
- `morning_mz{mz}.png` — box plot per m/z
- `morning_stats_summary.csv` — all p-values in one table

---

## Data

Raw mzML files are not included in this repository. They are archived at:

> *(add your institutional data repository or network share path here)*

To reproduce results, place mzML files in `files_MZml/` and run the pipeline
from step ①.

---

## Dependencies

All dependencies are managed via conda. See `environment.yml`.

| Package | Purpose |
|---------|---------|
| `pyopenms` | Mass trace detection and peak integration |
| `pymzml` | mzML file reading and TIC extraction |
| `numpy` / `pandas` | Numerical computation and data handling |
| `scipy` | Signal processing and statistical tests |
| `matplotlib` | Plotting |

---

## Citation

If you use this pipeline in published work, please cite the relevant
instrument and software:

- Waters QDa Performance Mass Detector
- Flowing Atmospheric-Pressure Afterglow (SICRIT) ion source
- pyOpenMS: Röst et al., *Nature Methods* 2016, doi:10.1038/nmeth.3959