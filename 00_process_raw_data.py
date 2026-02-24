import pymzml
import pandas as pd
import numpy as np
import os

def extract_mzml_data(mzml_dir='files_MZml', output_csv='mzml_peak_area_summary.csv'):
    """
    Extract peak area and acquisition time data from all mzML files in a directory.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    output_csv : str
        Name of output CSV file
    """
    all_data = []
    
    # Get list of mzML files
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            
            retention_times = []
            tic_values = []
            
            # Extract retention time and TIC from each MS1 spectrum
            for spectrum in run:
                if spectrum.ms_level == 1:
                    rt = spectrum.scan_time_in_minutes()
                    tic = spectrum.TIC
                    retention_times.append(rt)
                    tic_values.append(tic if tic else 0)
            
            # Calculate total peak area (integrate TIC over time)
            if len(retention_times) > 1:
                total_area = np.trapz(tic_values, retention_times)
            else:
                total_area = sum(tic_values)
            
            # Get acquisition time range
            start_time = min(retention_times) if retention_times else 0
            end_time = max(retention_times) if retention_times else 0
            
            all_data.append({
                'filename': filename,
                'sample_name': sample_name,
                'total_peak_area': total_area,
                'start_time_min': start_time,
                'end_time_min': end_time,
                'run_duration_min': end_time - start_time,
                'n_spectra': len(retention_times),
                'mean_tic': np.mean(tic_values) if tic_values else 0,
                'max_tic': max(tic_values) if tic_values else 0
            })
            print(f"  -> {len(retention_times)} spectra, area = {total_area:.2e}")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(all_data)
    df.to_csv(output_csv, index=False)
    
    print(f"\n{'='*60}")
    print(f"Saved: {output_csv}")
    print(f"Processed {len(all_data)} files successfully")
    print(f"{'='*60}\n")
    
    return df


def extract_mz_peaks(mzml_dir='files_MZml', output_csv='mzml_individual_peaks.csv', 
                     intensity_threshold=0):
    """
    Extract individual m/z peak data from all mzML files.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    output_csv : str
        Name of output CSV file
    intensity_threshold : float
        Minimum intensity to include a peak (default 0 = all peaks)
    """
    all_peaks = []
    
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            file_peak_count = 0
            
            for spectrum in run:
                if spectrum.ms_level == 1:
                    rt = spectrum.scan_time_in_minutes()
                    scan_id = spectrum.ID
                    
                    # Get all peaks (m/z, intensity pairs)
                    peaks = spectrum.peaks('raw')
                    
                    if peaks is not None and len(peaks) > 0:
                        for mz, intensity in peaks:
                            if intensity > intensity_threshold:
                                all_peaks.append({
                                    'sample_name': sample_name,
                                    'scan_id': scan_id,
                                    'retention_time_min': rt,
                                    'mz': mz,
                                    'intensity': intensity
                                })
                                file_peak_count += 1
            
            print(f"  -> Extracted {file_peak_count:,} peaks")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame and save to CSV
    print(f"\nCreating DataFrame with {len(all_peaks):,} total peaks...")
    df = pd.DataFrame(all_peaks)
    
    print(f"Saving to {output_csv}...")
    df.to_csv(output_csv, index=False)
    
    print(f"\n{'='*60}")
    print(f"Saved: {output_csv}")
    print(f"Total peaks extracted: {len(all_peaks):,}")
    print(f"{'='*60}\n")
    
    return df


# Dictionary of target compounds with their m/z values and tolerance
# Format: 'compound_name': {'mz': target_mz, 'tolerance': mz_tolerance}
# Add more compounds as needed
TARGET_COMPOUNDS = {
    'acetone_H+': {'mz': 59.0, 'tolerance': 0.5},  # Protonated acetone [M+H]+
    # Add more compounds below as needed, e.g.:
    # 'isoprene_H+': {'mz': 69.0, 'tolerance': 0.5},
    # 'ethanol_H+': {'mz': 47.0, 'tolerance': 0.5},
    # 'methanol_H+': {'mz': 33.0, 'tolerance': 0.5},
    # 'acetaldehyde_H+': {'mz': 45.0, 'tolerance': 0.5},
}


def extract_compound_traces(mzml_dir='files_MZml', 
                            output_csv='compound_traces.csv',
                            compounds=None,
                            intensity_threshold=0):
    """
    Extract intensity traces for specific compounds (by m/z) over time.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    output_csv : str
        Name of output CSV file
    compounds : dict
        Dictionary of compounds to track. If None, uses TARGET_COMPOUNDS.
        Format: {'name': {'mz': value, 'tolerance': value}}
    intensity_threshold : float
        Minimum intensity to include (default 0)
    """
    if compounds is None:
        compounds = TARGET_COMPOUNDS
    
    all_traces = []
    
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process")
    print(f"Tracking {len(compounds)} compound(s): {list(compounds.keys())}\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            
            for spectrum in run:
                if spectrum.ms_level == 1:
                    rt = spectrum.scan_time_in_minutes()
                    scan_id = spectrum.ID
                    
                    peaks = spectrum.peaks('raw')
                    
                    if peaks is not None and len(peaks) > 0:
                        # For each target compound
                        for compound_name, compound_info in compounds.items():
                            target_mz = compound_info['mz']
                            tolerance = compound_info['tolerance']
                            
                            # Find peaks within tolerance of target m/z
                            matching_intensity = 0
                            matching_mz = None
                            
                            for mz, intensity in peaks:
                                if abs(mz - target_mz) <= tolerance:
                                    # Sum intensities if multiple peaks match
                                    # Or take the closest/highest - here we sum
                                    if intensity > matching_intensity:
                                        matching_intensity = intensity
                                        matching_mz = mz
                            
                            if matching_intensity > intensity_threshold:
                                all_traces.append({
                                    'sample_name': sample_name,
                                    'compound': compound_name,
                                    'target_mz': target_mz,
                                    'observed_mz': matching_mz,
                                    'scan_id': scan_id,
                                    'retention_time_min': rt,
                                    'intensity': matching_intensity
                                })
            
            print(f"  -> Done")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame
    df = pd.DataFrame(all_traces)
    
    if len(df) > 0:
        # Calculate some summary stats per sample/compound
        print(f"\nTotal data points: {len(df):,}")
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        print(f"Saved: {output_csv}")
        
        # Also create a summary with integrated areas per sample/compound
        summary = df.groupby(['sample_name', 'compound']).agg({
            'intensity': ['sum', 'mean', 'max', 'count'],
            'retention_time_min': ['min', 'max']
        }).reset_index()
        summary.columns = ['sample_name', 'compound', 'total_intensity', 'mean_intensity', 
                          'max_intensity', 'n_scans', 'start_time', 'end_time']
        
        # Calculate integrated area (trapezoid approximation)
        area_data = []
        for (sample, compound), group in df.groupby(['sample_name', 'compound']):
            group_sorted = group.sort_values('retention_time_min')
            if len(group_sorted) > 1:
                area = np.trapz(group_sorted['intensity'], group_sorted['retention_time_min'])
            else:
                area = group_sorted['intensity'].sum()
            area_data.append({
                'sample_name': sample,
                'compound': compound,
                'integrated_area': area
            })
        
        area_df = pd.DataFrame(area_data)
        summary = summary.merge(area_df, on=['sample_name', 'compound'])
        
        summary_csv = output_csv.replace('.csv', '_summary.csv')
        summary.to_csv(summary_csv, index=False)
        print(f"Saved summary: {summary_csv}")
        
        print(f"\n{'='*60}")
        print("Summary per sample/compound:")
        print(summary.to_string())
        print(f"{'='*60}\n")
    else:
        print("No matching peaks found!")
    
    return df


def extract_binned_mz_traces(mzml_dir='files_MZml', 
                              output_csv='mz_binned_traces.csv',
                              mz_min=30, mz_max=350, bin_width=1.0,
                              intensity_threshold=0):
    """
    Extract intensity traces for all m/z values binned into specified width bins.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    output_csv : str
        Name of output CSV file
    mz_min : float
        Minimum m/z value to include
    mz_max : float
        Maximum m/z value to include
    bin_width : float
        Width of each m/z bin (e.g., 1.0 means bins centered at 30, 31, 32, etc.)
    intensity_threshold : float
        Minimum intensity to include (default 0)
    """
    # Create bin centers (e.g., 30, 31, 32, ... 350)
    bin_centers = np.arange(mz_min, mz_max + bin_width, bin_width)
    tolerance = bin_width / 2  # ±0.5 for bin_width=1.0
    
    print(f"Created {len(bin_centers)} m/z bins from {mz_min} to {mz_max}")
    print(f"Bin width: {bin_width} (tolerance: ±{tolerance})\n")
    
    all_traces = []
    
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            file_data_points = 0
            
            for spectrum in run:
                if spectrum.ms_level == 1:
                    rt = spectrum.scan_time_in_minutes()
                    scan_id = spectrum.ID
                    
                    peaks = spectrum.peaks('raw')
                    
                    if peaks is not None and len(peaks) > 0:
                        # Create a dictionary to accumulate intensity per bin for this scan
                        bin_intensities = {center: 0 for center in bin_centers}
                        
                        for mz, intensity in peaks:
                            if intensity > intensity_threshold and mz_min <= mz <= mz_max:
                                # Find which bin this m/z belongs to
                                bin_index = int(round((mz - mz_min) / bin_width))
                                if 0 <= bin_index < len(bin_centers):
                                    bin_center = bin_centers[bin_index]
                                    # Sum intensities within the same bin
                                    bin_intensities[bin_center] += intensity
                        
                        # Add non-zero bins to the data
                        for bin_center, total_intensity in bin_intensities.items():
                            if total_intensity > 0:
                                all_traces.append({
                                    'sample_name': sample_name,
                                    'mz_bin': bin_center,
                                    'scan_id': scan_id,
                                    'retention_time_min': rt,
                                    'intensity': total_intensity
                                })
                                file_data_points += 1
            
            print(f"  -> {file_data_points:,} data points")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame
    print(f"\nCreating DataFrame with {len(all_traces):,} total data points...")
    df = pd.DataFrame(all_traces)
    
    if len(df) > 0:
        # Save to CSV
        print(f"Saving to {output_csv}...")
        df.to_csv(output_csv, index=False)
        print(f"Saved: {output_csv}")
        
        # Create summary with integrated areas per sample/mz_bin
        print("\nCalculating summary statistics...")
        summary = df.groupby(['sample_name', 'mz_bin']).agg({
            'intensity': ['sum', 'mean', 'max', 'count'],
            'retention_time_min': ['min', 'max']
        }).reset_index()
        summary.columns = ['sample_name', 'mz_bin', 'total_intensity', 'mean_intensity', 
                          'max_intensity', 'n_scans', 'start_time', 'end_time']
        
        # Calculate integrated area (trapezoid approximation)
        area_data = []
        for (sample, mz_bin), group in df.groupby(['sample_name', 'mz_bin']):
            group_sorted = group.sort_values('retention_time_min')
            if len(group_sorted) > 1:
                area = np.trapz(group_sorted['intensity'], group_sorted['retention_time_min'])
            else:
                area = group_sorted['intensity'].sum()
            area_data.append({
                'sample_name': sample,
                'mz_bin': mz_bin,
                'integrated_area': area
            })
        
        area_df = pd.DataFrame(area_data)
        summary = summary.merge(area_df, on=['sample_name', 'mz_bin'])
        
        summary_csv = output_csv.replace('.csv', '_summary.csv')
        summary.to_csv(summary_csv, index=False)
        print(f"Saved summary: {summary_csv}")
        
        # Show unique m/z bins found
        unique_bins = sorted(df['mz_bin'].unique())
        print(f"\n{'='*60}")
        print(f"Total data points: {len(df):,}")
        print(f"Unique m/z bins with data: {len(unique_bins)}")
        print(f"m/z bins range: {min(unique_bins)} to {max(unique_bins)}")
        print(f"{'='*60}\n")
        
        # Show sample of the summary (first few m/z bins for first sample)
        print("Sample of summary data (first sample, first 10 m/z bins):")
        first_sample = summary['sample_name'].iloc[0]
        print(summary[summary['sample_name'] == first_sample].head(10).to_string())
    else:
        print("No data found!")
    
    return df


def extract_tic_with_breath_detection(mzml_dir='files_MZml', 
                                       output_csv='tic_with_labels.csv',
                                       tic_increase_threshold=10000000,
                                       time_window_sec=0.5,
                                       breath_duration_sec=5.0):
    """
    Extract TIC data and label scans as 'breath_sample' or 'system_background'.
    
    Breath samples are detected when TIC increases by more than the threshold
    within the specified time window. Once a breath is detected, scans are 
    labelled as 'breath_sample' for the breath_duration period.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    output_csv : str
        Name of output CSV file
    tic_increase_threshold : float
        Minimum TIC increase to trigger breath detection (default 10,000,000)
    time_window_sec : float
        Time window in seconds to check for TIC increase (default 0.5)
    breath_duration_sec : float
        How long to label as breath after detection (default 5.0 seconds)
    """
    all_data = []
    
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process")
    print(f"Breath detection parameters:")
    print(f"  - TIC increase threshold: {tic_increase_threshold:,}")
    print(f"  - Time window: {time_window_sec} seconds")
    print(f"  - Breath duration: {breath_duration_sec} seconds\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            
            # First pass: collect all TIC data
            scan_data = []
            for spectrum in run:
                if spectrum.ms_level == 1:
                    rt_min = spectrum.scan_time_in_minutes()
                    rt_sec = rt_min * 60
                    tic = spectrum.TIC if spectrum.TIC else 0
                    scan_id = spectrum.ID
                    scan_data.append({
                        'scan_id': scan_id,
                        'rt_min': rt_min,
                        'rt_sec': rt_sec,
                        'tic': tic
                    })
            
            if len(scan_data) < 2:
                print(f"  -> Skipping (not enough scans)")
                continue
            
            # Convert to arrays for easier processing
            rt_sec = np.array([s['rt_sec'] for s in scan_data])
            tic = np.array([s['tic'] for s in scan_data])
            
            # Detect breath events based on TIC increase
            breath_start_times = []
            
            for i in range(1, len(scan_data)):
                # Calculate TIC change from previous scan
                dt = rt_sec[i] - rt_sec[i-1]
                d_tic = tic[i] - tic[i-1]
                
                # Check if this is a large increase within the time window
                if dt <= time_window_sec and d_tic >= tic_increase_threshold:
                    breath_start_times.append(rt_sec[i])
            
            # Merge overlapping breath events
            merged_breath_times = []
            for start_time in breath_start_times:
                # Check if this overlaps with an existing breath period
                merged = False
                for j, existing_start in enumerate(merged_breath_times):
                    if abs(start_time - existing_start) < breath_duration_sec:
                        # Keep the earlier start time
                        merged_breath_times[j] = min(existing_start, start_time)
                        merged = True
                        break
                if not merged:
                    merged_breath_times.append(start_time)
            
            # Label each scan
            breath_count = 0
            current_breath_num = 0
            
            for i, scan in enumerate(scan_data):
                # Check if this scan is within a breath period
                label = 'system_background'
                breath_num = None
                
                for j, breath_start in enumerate(merged_breath_times):
                    if breath_start <= scan['rt_sec'] <= breath_start + breath_duration_sec:
                        label = 'breath_sample'
                        breath_num = j + 1
                        break
                
                all_data.append({
                    'sample_name': sample_name,
                    'scan_id': scan['scan_id'],
                    'retention_time_min': scan['rt_min'],
                    'retention_time_sec': scan['rt_sec'],
                    'tic': scan['tic'],
                    'label': label,
                    'breath_number': breath_num
                })
                
                if label == 'breath_sample':
                    breath_count += 1
            
            n_breaths = len(merged_breath_times)
            n_background = len(scan_data) - breath_count
            print(f"  -> {len(scan_data)} scans: {n_breaths} breath events detected, "
                  f"{breath_count} breath scans, {n_background} background scans")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame and save
    df = pd.DataFrame(all_data)
    df.to_csv(output_csv, index=False)
    
    # Summary statistics
    if len(df) > 0:
        summary = df.groupby(['sample_name', 'label']).agg({
            'tic': ['count', 'mean', 'max'],
            'retention_time_min': ['min', 'max']
        }).reset_index()
        summary.columns = ['sample_name', 'label', 'n_scans', 'mean_tic', 'max_tic', 
                          'start_time', 'end_time']
        
        summary_csv = output_csv.replace('.csv', '_summary.csv')
        summary.to_csv(summary_csv, index=False)
        
        print(f"\n{'='*60}")
        print(f"Saved: {output_csv}")
        print(f"Saved summary: {summary_csv}")
        print(f"Total scans: {len(df):,}")
        print(f"{'='*60}\n")
        
        print("Summary by sample and label:")
        print(summary.to_string())
    
    return df


def calculate_breath_averaged_peaks(mzml_dir='files_MZml',
                                     tic_labels_csv='tic_with_labels.csv',
                                     output_csv='breath_averaged_peaks.csv',
                                     mz_min=30, mz_max=350, bin_width=1.0,
                                     intensity_threshold=1000):
    """
    Calculate average peak areas for breath samples only, using the breath labels
    from the TIC detection.
    
    Parameters:
    -----------
    mzml_dir : str
        Path to directory containing mzML files
    tic_labels_csv : str
        Path to CSV with breath labels (from extract_tic_with_breath_detection)
    output_csv : str
        Name of output CSV file
    mz_min, mz_max : float
        m/z range to bin
    bin_width : float
        Width of each m/z bin
    intensity_threshold : float
        Minimum intensity to include
    """
    # Load the breath labels
    print(f"Loading breath labels from {tic_labels_csv}...")
    labels_df = pd.read_csv(tic_labels_csv)
    
    # Create a lookup for breath scans: (sample_name, scan_id) -> (label, breath_number)
    breath_lookup = {}
    for _, row in labels_df.iterrows():
        key = (row['sample_name'], row['scan_id'])
        breath_lookup[key] = (row['label'], row['breath_number'])
    
    print(f"Loaded labels for {len(breath_lookup):,} scans")
    
    # Create bin centers
    bin_centers = np.arange(mz_min, mz_max + bin_width, bin_width)
    print(f"Created {len(bin_centers)} m/z bins from {mz_min} to {mz_max}\n")
    
    all_breath_data = []
    
    mzml_files = sorted([f for f in os.listdir(mzml_dir) if f.endswith('.mzML')])
    print(f"Found {len(mzml_files)} mzML files to process\n")
    
    for filename in mzml_files:
        filepath = os.path.join(mzml_dir, filename)
        sample_name = filename.replace('.mzML', '')
        print(f"Processing: {filename}...")
        
        try:
            run = pymzml.run.Reader(filepath)
            breath_scans = 0
            background_scans = 0
            
            for spectrum in run:
                if spectrum.ms_level == 1:
                    scan_id = spectrum.ID
                    rt = spectrum.scan_time_in_minutes()
                    
                    # Look up the label for this scan
                    key = (sample_name, scan_id)
                    if key not in breath_lookup:
                        continue
                    
                    label, breath_num = breath_lookup[key]
                    
                    peaks = spectrum.peaks('raw')
                    
                    if peaks is not None and len(peaks) > 0:
                        # Bin the peaks
                        bin_intensities = {center: 0 for center in bin_centers}
                        
                        for mz, intensity in peaks:
                            if intensity > intensity_threshold and mz_min <= mz <= mz_max:
                                bin_index = int(round((mz - mz_min) / bin_width))
                                if 0 <= bin_index < len(bin_centers):
                                    bin_center = bin_centers[bin_index]
                                    bin_intensities[bin_center] += intensity
                        
                        # Store data for each bin
                        for bin_center, total_intensity in bin_intensities.items():
                            all_breath_data.append({
                                'sample_name': sample_name,
                                'scan_id': scan_id,
                                'retention_time_min': rt,
                                'mz_bin': bin_center,
                                'intensity': total_intensity,
                                'label': label,
                                'breath_number': breath_num
                            })
                    
                    if label == 'breath_sample':
                        breath_scans += 1
                    else:
                        background_scans += 1
            
            print(f"  -> {breath_scans} breath scans, {background_scans} background scans")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    # Create DataFrame
    print(f"\nCreating DataFrame...")
    df = pd.DataFrame(all_breath_data)
    
    if len(df) == 0:
        print("No data found!")
        return None
    
    # Calculate averages for breath samples only
    print("Calculating breath sample averages...")
    breath_df = df[df['label'] == 'breath_sample']
    background_df = df[df['label'] == 'system_background']
    
    # Average intensity per sample and m/z bin for breath samples
    breath_avg = breath_df.groupby(['sample_name', 'mz_bin']).agg({
        'intensity': ['mean', 'std', 'sum', 'count']
    }).reset_index()
    breath_avg.columns = ['sample_name', 'mz_bin', 'breath_mean_intensity', 
                          'breath_std_intensity', 'breath_total_intensity', 'breath_n_scans']
    
    # Average intensity per sample and m/z bin for background
    background_avg = background_df.groupby(['sample_name', 'mz_bin']).agg({
        'intensity': ['mean', 'std', 'sum', 'count']
    }).reset_index()
    background_avg.columns = ['sample_name', 'mz_bin', 'background_mean_intensity', 
                              'background_std_intensity', 'background_total_intensity', 'background_n_scans']
    
    # Merge breath and background data
    combined = breath_avg.merge(background_avg, on=['sample_name', 'mz_bin'], how='outer')
    combined = combined.fillna(0)
    
    # Calculate breath-to-background ratio
    combined['breath_background_ratio'] = np.where(
        combined['background_mean_intensity'] > 0,
        combined['breath_mean_intensity'] / combined['background_mean_intensity'],
        np.inf
    )
    
    # Calculate background-subtracted breath intensity
    combined['breath_minus_background'] = combined['breath_mean_intensity'] - combined['background_mean_intensity']
    
    # Save full data
    df.to_csv(output_csv.replace('.csv', '_full.csv'), index=False)
    print(f"Saved full data: {output_csv.replace('.csv', '_full.csv')}")
    
    # Save averaged data
    combined.to_csv(output_csv, index=False)
    print(f"Saved averaged data: {output_csv}")
    
    # Create a pivot table: samples as rows, m/z bins as columns
    pivot_breath = breath_avg.pivot(index='sample_name', columns='mz_bin', values='breath_mean_intensity')
    pivot_breath = pivot_breath.fillna(0)
    pivot_csv = output_csv.replace('.csv', '_pivot.csv')
    pivot_breath.to_csv(pivot_csv)
    print(f"Saved pivot table: {pivot_csv}")
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total data points: {len(df):,}")
    print(f"  Breath scans: {len(breath_df):,}")
    print(f"  Background scans: {len(background_df):,}")
    print(f"  Unique samples: {df['sample_name'].nunique()}")
    print(f"  m/z bins with data: {df['mz_bin'].nunique()}")
    print(f"{'='*60}\n")
    
    # Show sample of the averaged data
    print("Sample of averaged data (first sample, showing key m/z bins):")
    first_sample = combined['sample_name'].iloc[0]
    sample_data = combined[combined['sample_name'] == first_sample]
    # Show bins with significant breath signal
    significant = sample_data[sample_data['breath_mean_intensity'] > 10000].head(15)
    print(significant[['sample_name', 'mz_bin', 'breath_mean_intensity', 
                       'background_mean_intensity', 'breath_background_ratio']].to_string())
    
    return combined


if __name__ == '__main__':
    # Run the summary extraction
    '''df_summary = extract_mzml_data()
    print(df_summary.to_string())
    
    # Extract individual m/z peaks (this may take a while and produce a large file)
    df_peaks = extract_mz_peaks(intensity_threshold=5000)  # Filter out noise
    print(f"\nPeak data shape: {df_peaks.shape}")
    print(f"\nFirst 20 rows:")
    print(df_peaks.head(20).to_string())'''
    
    '''# Track specific compounds over time
    df_traces = extract_compound_traces(intensity_threshold=1000)
    print(f"\nTrace data shape: {df_traces.shape}")'''
    
    '''# Extract binned m/z traces (1.0 m/z bins = ±0.5 tolerance)
    df_binned = extract_binned_mz_traces(
        mz_min=30, 
        mz_max=350, 
        bin_width=1.0,  # Creates bins at 30±0.5, 31±0.5, etc.
        intensity_threshold=1000
    )
    print(f"\nBinned data shape: {df_binned.shape}")'''
    
    tic_path = os.path.join('results_TIC', 'tic_with_labels.csv')
    os.makedirs(os.path.dirname(tic_path), exist_ok=True)
    #Extract TIC with breath detection labels
    df_tic = extract_tic_with_breath_detection(
        output_csv = tic_path,
        tic_increase_threshold=10000000,  # 10 million TIC increase
        time_window_sec=0.5,               # within 0.5 seconds
        breath_duration_sec=5.0            # label as breath for 5 seconds after detection
    )
    print(f"\nTIC data shape: {df_tic.shape}")
    
    '''# Calculate breath-averaged peak areas using the labels
    df_breath_avg = calculate_breath_averaged_peaks(
        tic_labels_csv='tic_with_labels.csv',
        mz_min=30,
        mz_max=350,
        bin_width=1.0,
        intensity_threshold=1000
    )
    print(f"\nBreath averaged data shape: {df_breath_avg.shape}")'''


