"""
Detect breath samples using smoothed TIC signal
and plot with start/end times for each exhalation
"""

import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import os

# Add Mappings for Anonymization
NAME_MAPPING = {
    'Volunteer 1': 'Volunteer 1',
    'Volunteer 3': 'Volunteer 3',
    'Volunteer 2': 'Volunteer 2',
    'ambient': 'ambient'
}

COLOR_MAP = {
    'Volunteer 1': 'tab:orange',
    'Volunteer 2': 'tab:blue',
    'Volunteer 3': 'tab:cyan',
    'ambient': 'gray',
    'unknown': 'black'
}

# Load the TIC data
print("Loading TIC data...")
df = pd.read_csv('results_TIC/tic_with_labels.csv')

# Manual overrides for specific breaths where auto-detection fails
# Format: {sample_name: {breath_number: (start_min, end_min)}}
MANUAL_OVERRIDES = {
    '06Nov_09': {
        1: (0.7, 0.97),  # 0:36 - 0:58
        },
    '8Oct_002': {
        5: (4.833, 5.500),   # 4:50 - 5:30
        7: (6.417, 6.917),   # 6:25 - 6:55
        10: (9.167, 9.667),  # 9:10 - 9:40
    },
    '8Oct_004': {
        10: (10.000, 10.500),  # 10:00 - 10:30
    },
    '8Oct_005': {
        1: (0.667, 1.250),   # 0:40 - 1:15
        3: (3.000, 3.667),   # 3:00 - 3:40
        5: (5.917, 6.500),   # 5:55 - 6:30
        6: (6.750, 7.250),   # 6:45 - 7:15
    },
    '8Oct_008': {
        5: (6.833, 7.500),   # 6:50 - 7:30
    },
}

# Expected number of breaths per sample group
def get_expected_breaths(sample_name):
    if sample_name.startswith('06Nov'):
        return 7
    elif sample_name.startswith('8Oct'):
        return 10
    elif sample_name == 'DSD_29Sept2025_011':
        return 12  # 12 breath samples in this file
    elif sample_name == 'DSD_29Sept2025_019':
        return 8  # 8 breath samples in this file
    elif sample_name == 'DSD_29Sept2025_014':
        return 3  # samples 3 and 4 are a single sample
    elif sample_name == 'DSD_29Sept2025_015':
        return 3  # samples 3 and 4 are a single sample
    elif sample_name.startswith('DSD'):
        return 4
    return 5

def detect_breaths_from_tic(sample_data, expected_n, sigma=3):
    """
    Detect breath events by finding peaks in smoothed TIC signal.
    
    Parameters:
    -----------
    sample_data : DataFrame
        Data for one sample with retention_time_min and tic columns
    expected_n : int
        Expected number of breath events
    sigma : float
        Gaussian smoothing sigma (in data points)
    
    Returns:
    --------
    List of breath event dictionaries, smoothed signal
    """
    sample_data = sample_data.sort_values('retention_time_min').reset_index(drop=True)
    times = sample_data['retention_time_min'].values
    tic = sample_data['tic'].values
    
    # Smooth the signal
    smoothed = gaussian_filter1d(tic.astype(float), sigma=sigma)
    
    # Calculate baseline (lower percentile of smoothed signal)
    baseline = np.percentile(smoothed, 10)
    signal_range = smoothed.max() - baseline
    
    # Try multiple parameter combinations to find the best match
    best_peaks = None
    best_diff = float('inf')
    best_properties = None
    
    # More aggressive parameter search
    prominence_factors = [0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03]
    height_factors = [0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05, 0.03]
    
    for prominence_factor in prominence_factors:
        for height_factor in height_factors:
            prominence = signal_range * prominence_factor
            height = baseline + signal_range * height_factor
            # Cap min_distance at 50 to avoid missing early peaks
            min_distance = min(50, max(3, len(times) // (expected_n * 5)))
            
            peaks, properties = find_peaks(
                smoothed, 
                prominence=prominence,
                distance=min_distance,
                height=height
            )
            
            diff = abs(len(peaks) - expected_n)
            # Prefer exact match, but if not, prefer slightly over rather than under
            if diff < best_diff or (diff == best_diff and len(peaks) > len(best_peaks) if best_peaks is not None else True):
                if len(peaks) <= expected_n + 2:  # Don't allow too many extra
                    best_diff = diff
                    best_peaks = peaks
                    best_properties = properties
            
            if len(peaks) == expected_n:
                break
        if best_diff == 0:
            break
    
    peaks = best_peaks if best_peaks is not None else np.array([])
    
    # If we have too few peaks, try with even lower threshold
    if len(peaks) < expected_n - 1:
        for prom in [0.02, 0.015, 0.01]:
            prominence = signal_range * prom
            height = baseline + signal_range * 0.02
            min_distance = min(50, max(2, len(times) // (expected_n * 6)))
            
            peaks, properties = find_peaks(
                smoothed, 
                prominence=prominence,
                distance=min_distance,
                height=height
            )
            
            if len(peaks) >= expected_n - 1:
                # Take the top N by prominence
                if len(peaks) > expected_n:
                    prominences = properties['prominences']
                    top_indices = np.argsort(prominences)[-(expected_n):]
                    peaks = np.sort(peaks[top_indices])
                break
    
    # Find start and end times for each breath
    # Use a threshold based on the local signal
    breath_events = []
    
    for peak_idx in peaks:
        peak_time = times[peak_idx]
        peak_value = smoothed[peak_idx]
        
        # Local baseline around the peak
        local_start = max(0, peak_idx - 50)
        local_end = min(len(smoothed), peak_idx + 50)
        local_baseline = np.percentile(smoothed[local_start:local_end], 20)
        
        # Threshold at 30% of peak height above local baseline
        threshold = local_baseline + (peak_value - local_baseline) * 0.25
        
        # Find start (go backwards until below threshold)
        start_idx = peak_idx
        while start_idx > 0 and smoothed[start_idx] > threshold:
            start_idx -= 1
        start_time = times[start_idx]
        
        # Find end (go forwards until below threshold)
        end_idx = peak_idx
        while end_idx < len(smoothed) - 1 and smoothed[end_idx] > threshold:
            end_idx += 1
        end_time = times[end_idx]
        
        breath_events.append({
            'start_time': start_time,
            'peak_time': peak_time,
            'end_time': end_time,
            'peak_tic': tic[peak_idx],
            'smoothed_peak': smoothed[peak_idx],
            'duration_sec': (end_time - start_time) * 60
        })
    
    return breath_events, smoothed

# Process all samples
all_breath_events = []
smoothed_data = {}

samples = sorted(df['sample_name'].unique())
# Remove 8Oct_006 which has almost no data
samples = [s for s in samples if s != '8Oct_006']

print(f"\nDetecting breath events for {len(samples)} samples...\n")

for sample in samples:
    sample_data = df[df['sample_name'] == sample].copy()
    sample_data = sample_data.sort_values('retention_time_min').reset_index(drop=True)
    expected_n = get_expected_breaths(sample)
    
    breath_events, smoothed = detect_breaths_from_tic(sample_data, expected_n)
    smoothed_data[sample] = smoothed
    
    # Apply manual overrides if available
    if sample in MANUAL_OVERRIDES:
        times = sample_data['retention_time_min'].values
        tic = sample_data['tic'].values
        
        for breath_num, (start_time, end_time) in MANUAL_OVERRIDES[sample].items():
            # Find the breath event to override (by breath number)
            if breath_num <= len(breath_events):
                # Find peak within the manual region
                mask = (times >= start_time) & (times <= end_time)
                if mask.any():
                    region_indices = np.where(mask)[0]
                    peak_idx_in_region = np.argmax(smoothed[mask])
                    peak_idx = region_indices[peak_idx_in_region]
                    peak_time = times[peak_idx]
                    
                    # Update the breath event
                    breath_events[breath_num - 1] = {
                        'start_time': start_time,
                        'peak_time': peak_time,
                        'end_time': end_time,
                        'peak_tic': tic[peak_idx],
                        'smoothed_peak': smoothed[peak_idx],
                        'duration_sec': (end_time - start_time) * 60
                    }
        
        print(f"{sample}: detected {len(breath_events)} breaths ✓ (with {len(MANUAL_OVERRIDES[sample])} manual corrections)")
    else:
        status = "✓" if len(breath_events) == expected_n else f"(expected {expected_n})"
        print(f"{sample}: detected {len(breath_events)} breaths {status}")
    
    for i, event in enumerate(breath_events):
        event['sample_name'] = sample
        event['breath_number'] = i + 1
        all_breath_events.append(event)

# Save breath events to CSV
breath_df = pd.DataFrame(all_breath_events)
breath_csv_path = os.path.join('results_TIC', 'tic_breath_events.csv')
breath_df.to_csv(breath_csv_path, index=False)
print(f"\nSaved breath events to: {breath_csv_path}")

# Create visualization
def get_color(sample_name):
    if sample_name.startswith('06Nov'):
        return 'blue'
    elif sample_name.startswith('8Oct'):
        return 'red'
    elif sample_name.startswith('DSD'):
        return 'green'
    return 'gray'

# Plot individual samples with breath regions
n_samples = len(samples)
n_cols = 4
n_rows = int(np.ceil(n_samples / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4*n_rows))
axes = axes.flatten()

for i, sample in enumerate(samples):
    ax = axes[i]
    sample_data = df[df['sample_name'] == sample].sort_values('retention_time_min')
    times = sample_data['retention_time_min'].values
    tic = sample_data['tic'].values
    smoothed = smoothed_data[sample]
    
    color = get_color(sample)
    
    # Plot raw TIC signal
    ax.plot(times, tic, color=color, alpha=0.5, linewidth=0.5, label='Raw TIC')
    
    # Plot smoothed signal
    ax.plot(times, smoothed, color=color, linewidth=1.5, label='Smoothed')
    
    # Highlight breath regions
    sample_breaths = breath_df[breath_df['sample_name'] == sample]
    for j, (_, breath) in enumerate(sample_breaths.iterrows()):
        ax.axvspan(breath['start_time'], breath['end_time'], 
                   alpha=0.25, color='yellow')
        ax.axvline(breath['peak_time'], color='red', linestyle='--', 
                   alpha=0.6, linewidth=0.8)
        # Label breath number
        ax.text(breath['peak_time'], smoothed.max() * 0.95, str(j+1),
                fontsize=7, ha='center', color='darkred')
    
    expected = get_expected_breaths(sample)
    detected = len(sample_breaths)
    match = "✓" if detected == expected else f"(exp:{expected})"
    
    ax.set_title(f"{sample} - {detected} breaths {match}", fontsize=10)
    ax.set_xlabel('Time (min)', fontsize=8)
    ax.set_ylabel('TIC', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    if i == 0:
        ax.legend(fontsize=7, loc='upper right')

# Hide empty subplots
for i in range(n_samples, len(axes)):
    axes[i].set_visible(False)

plt.suptitle('TIC with Detected Breath Events\n(Yellow = breath region, Red dashed = peak, Numbers = breath #)', 
             fontsize=12, y=1.02)
plt.tight_layout()
plot_path = os.path.join('results_TIC', 'tic_breath_detection.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Saved plot to: {plot_path}")

# Summary table
print("\n" + "="*70)
print("Breath Detection Summary (from TIC)")
print("="*70)

summary_data = []
for sample in samples:
    sample_breaths = breath_df[breath_df['sample_name'] == sample]
    expected = get_expected_breaths(sample)
    summary_data.append({
        'sample_name': sample,
        'detected': len(sample_breaths),
        'expected': expected,
        'match': '✓' if len(sample_breaths) == expected else '✗',
        'mean_duration_sec': sample_breaths['duration_sec'].mean(),
        'first_breath_min': sample_breaths['start_time'].min(),
        'last_breath_min': sample_breaths['end_time'].max()
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

# Count matches
matches = sum(1 for d in summary_data if d['match'] == '✓')
print(f"\nMatched expected count: {matches}/{len(samples)} samples")

def save_individual_plots(df, smoothed_data, breath_df):
    """Generate individual plots for each sample with anonymized names"""
    print("\nGenerating individual breath plots...")
    
    # Create output directories
    os.makedirs('individual_breath_plots', exist_ok=True)
    os.makedirs('individual_breath_plots_middle50', exist_ok=True)
    
    # Load sample record for person mapping
    try:
        sample_record = pd.read_csv('sample_record.csv')
        # Clean up column names if needed
        sample_record.columns = [c.strip() for c in sample_record.columns]
    except Exception as e:
        print(f"Warning: Could not load sample_record.csv: {e}")
        sample_record = pd.DataFrame()
    
    for sample in samples:
        print(f"Processing {sample}...")
        # Prepare data
        sample_data = df[df['sample_name'] == sample].sort_values('retention_time_min')
        times = sample_data['retention_time_min'].values
        tic = sample_data['tic'].values
        smoothed = smoothed_data[sample]
        sample_breaths = breath_df[breath_df['sample_name'] == sample]
        
        # Get person info for this file
        file_records = pd.DataFrame()
        if not sample_record.empty:
            file_records = sample_record[sample_record['File'] == sample].sort_values('sample')
        
        # --- Plot 1: Full Breath Regions ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(times, tic, color='gray', linewidth=0.5, alpha=0.5, label='Raw TIC')
        ax.plot(times, smoothed, color='black', linewidth=1.0, alpha=0.7, label='Smoothed TIC')
        
        # Track labels for legend
        legend_labels = set()
        
        for i, (_, breath) in enumerate(sample_breaths.iterrows()):
            print(f"Plotting {sample} breath {i+1}/{len(sample_breaths)}")
            breath_num = i + 1
            
            # Determine person
            person = 'unknown'
            if not file_records.empty and len(file_records) >= breath_num:
                # Assuming 1-to-1 mapping of detected breaths to sample records
                try:
                    original_name = file_records.iloc[i]['Person_sampled']
                    person = NAME_MAPPING.get(original_name, original_name)
                except:
                    pass
            
            color = COLOR_MAP.get(person, 'gray')
            
            # Highlight full breath
            label = person if person not in legend_labels else None
            if label:
                legend_labels.add(label)
                
            ax.axvspan(breath['start_time'], breath['end_time'], 
                       alpha=0.5, color=color, label=label)
            
            # Label
            mid_time = (breath['start_time'] + breath['end_time']) / 2
            ax.text(mid_time, breath['smoothed_peak'], f"{breath_num}", 
                    ha='center', va='bottom', fontsize=9)

        ax.set_title(f"{sample} - Breath Detection", fontsize=16)
        ax.set_xlabel('Time (min)', fontsize=12)
        ax.set_ylabel('TIC', fontsize=12)
        ax.legend(loc='upper right', fontsize=11)
        ax.tick_params(labelsize=11)
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig(os.path.join('individual_breath_plots', f'{sample}.png'), dpi=150)
        plt.close()
        
        # --- Plot 2: Middle 50% Regions ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(times, tic, color='gray', linewidth=0.5, alpha=0.5, label='Raw TIC')
        ax.plot(times, smoothed, color='black', linewidth=1.0, alpha=0.7, label='Smoothed TIC')
        
        legend_labels = set()
        
        for i, (_, breath) in enumerate(sample_breaths.iterrows()):
            breath_num = i + 1
            
            # Determine person
            person = 'unknown'
            if not file_records.empty and len(file_records) >= breath_num:
                try:
                    original_name = file_records.iloc[i]['Person_sampled']
                    person = NAME_MAPPING.get(original_name, original_name)
                except:
                    pass
            
            color = COLOR_MAP.get(person, 'gray')
            
            # Calculate middle 50%
            duration = breath['end_time'] - breath['start_time']
            mid_start = breath['start_time'] + 0.25 * duration
            mid_end = breath['end_time'] - 0.25 * duration
            
            # Highlight middle 50%
            label = person if person not in legend_labels else None
            if label:
                legend_labels.add(label)
                
            ax.axvspan(mid_start, mid_end, 
                       alpha=0.5, color=color, label=label)
            
            # Show full range as outline or lighter
            ax.axvspan(breath['start_time'], breath['end_time'], alpha=0.1, color=color)
            
            # Label
            ax.text((mid_start + mid_end)/2, breath['smoothed_peak'], f"{breath_num}", 
                    ha='center', va='bottom', fontsize=9)

        ax.set_title(f"{sample} - Middle 50% Selection", fontsize=16)
        ax.set_xlabel('Time (min)', fontsize=12)
        ax.set_ylabel('TIC', fontsize=12)
        ax.legend(loc='upper right', fontsize=11)
        ax.tick_params(labelsize=11)
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig(os.path.join('individual_breath_plots_middle50', f'{sample}_middle50.png'), dpi=150)
        plt.close()

    print(f"Saved {len(samples)} individual plots to '{sample}.png'")
    print(f"Saved {len(samples)} middle 50% plots to individual_breath_plots_middle50")
save_individual_plots(df, smoothed_data, breath_df)

plt.show()
print("\nDone!")