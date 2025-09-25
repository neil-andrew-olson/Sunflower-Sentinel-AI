#!/usr/bin/env python3
"""
Sunflower Machine Learning Analysis for QGIS
Advanced ML-based bloom detection, row segmentation, and plant counting

This script uses machine learning to:
- Segment individual rows within plots
- Detect sunflower blooms
- Count plant stands
- Generate per-row and per-plot statistics

Requirements:
- QGIS 3.x with Python support
- scikit-learn, numpy, scipy, pandas
- Training data (labeled examples of rows, blooms, plants)

Usage:
1. Prepare training data (see prepare_training_data())
2. Train models: train_models()
3. Run analysis: analyze_field_plots()
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy import ndimage
from osgeo import gdal, gdalconst

# QGIS imports
try:
    from qgis.core import *
    import qgis.utils
    QGIS_AVAILABLE = True
except ImportError:
    QGIS_AVAILABLE = False
    print("Warning: Not running in QGIS environment")

# Optional ML imports
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    SKLEARN_AVAILABLE = True
    print("scikit-learn available for advanced ML features")
except ImportError:
    SKLEARN_AVAILABLE = False
    print("scikit-learn not available - using scipy-only analysis")

def load_raster_as_array(raster_path, band=1):
    """Load single band from raster as numpy array"""
    dataset = gdal.Open(raster_path, gdalconst.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Could not open {raster_path}")

    band_data = dataset.GetRasterBand(band).ReadAsArray().astype(np.float32)
    geotransform = dataset.GetGeoTransform()
    projection = dataset.GetProjection()

    dataset = None
    return band_data, geotransform, projection

def extract_row_features(ndvi_raster, classified_raster, window_size=50):
    """
    Extract features for row detection ML model

    Parameters:
    ndvi_raster: NDVI vegetation index array
    classified_raster: classified vegetation array
    window_size: size of sliding window for feature extraction

    Returns:
    feature matrix and labels for training
    """
    rows, cols = ndvi_raster.shape
    features = []
    labels = []

    # Slide window across image to extract row features
    for i in range(0, rows - window_size, window_size // 2):
        for j in range(0, cols - window_size, window_size // 2):
            # Extract window
            ndvi_window = ndvi_raster[i:i+window_size, j:j+window_size]
            class_window = classified_raster[i:i+window_size, j:j+window_size]

            # Calculate features
            features_dict = {
                'ndvi_mean': np.nanmean(ndvi_window),
                'ndvi_std': np.nanstd(ndvi_window),
                'ndvi_max': np.nanmax(ndvi_window),
                'ndvi_min': np.nanmin(ndvi_window),
                'class_mean': np.nanmean(class_window),
                'class_std': np.nanstd(class_window),
                'class_mode': np.nanmedian(class_window),  # Most common class
                'window_row': i // window_size,
                'window_col': j // window_size
            }

            features.append(list(features_dict.values()))

            # Label as row/non-row (this would be manually labeled in training)
            # For now, simple heuristic - high NDVI areas are likely rows
            is_row = 1 if features_dict['ndvi_mean'] > 0.3 else 0
            labels.append(is_row)

    return np.array(features), np.array(labels)

def segment_rows(image_path, model_path):
    """
    Use trained model to segment rows in the field

    Parameters:
    image_path: path to multispectral image
    model_path: path to trained row segmentation model

    Returns:
    binary mask of row locations
    """
    # Load NDVI and classified rasters
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    ndvi_path = f"{base_name}_ndvi.tif"
    classified_path = f"{base_name}_classified.tif"

    ndvi_array, geotransform, projection = load_raster_as_array(ndvi_path)
    class_array, _, _ = load_raster_as_array(classified_path)

    # Extract features
    features, _ = extract_row_features(ndvi_array, class_array)

    # Load trained model
    import joblib
    model = joblib.load(model_path)

    # Predict row locations
    predictions = model.predict(features)

    # Reconstruct row mask from predictions
    rows, cols = ndvi_array.shape
    window_size = 50
    row_mask = np.zeros((rows, cols), dtype=np.uint8)

    pred_idx = 0
    for i in range(0, rows - window_size, window_size // 2):
        for j in range(0, cols - window_size, window_size // 2):
            if pred_idx < len(predictions) and predictions[pred_idx] == 1:
                row_mask[i:i+window_size, j:j+window_size] = 1
            pred_idx += 1

    # Clean up mask with morphological operations
    from scipy import ndimage
    row_mask = ndimage.binary_opening(row_mask, structure=np.ones((5,5)))
    row_mask = ndimage.binary_closing(row_mask, structure=np.ones((10,1)))  # Vertical lines for rows

    return row_mask

def detect_blooms(ndvi_raster, evi_raster, row_mask, bloom_threshold=0.6):
    """
    Detect blooms within identified rows

    Parameters:
    ndvi_raster, evi_raster: vegetation index arrays
    row_mask: binary mask of row locations
    bloom_threshold: NDVI threshold for bloom detection

    Returns:
    bloom locations and confidence scores
    """
    # Combine indices for bloom detection
    bloom_score = (ndvi_raster + evi_raster) / 2

    # Only consider blooms within rows
    bloom_mask = (bloom_score > bloom_threshold) & (row_mask > 0)

    # Filter noise with morphological operations
    bloom_mask = ndimage.binary_opening(bloom_mask, structure=np.ones((3,3)))
    bloom_mask = ndimage.label(bloom_mask)[0]  # Connected components

    return bloom_mask

def count_plants(bloom_mask, min_plant_size=10, max_plant_size=1000):
    """
    Count individual plants from bloom detection mask

    Parameters:
    bloom_mask: labeled bloom regions
    min_plant_size, max_plant_size: size thresholds for valid plants

    Returns:
    plant count and locations
    """
    labeled_plants, num_plants = ndimage.label(bloom_mask)
    plant_sizes = ndimage.sum(bloom_mask, labeled_plants, range(1, num_plants + 1))

    # Filter plants by size
    valid_plants = (plant_sizes >= min_plant_size) & (plant_sizes <= max_plant_size)
    valid_count = np.sum(valid_plants)

    # Get centroids of valid plants
    centroids = []
    for i in range(1, num_plants + 1):
        if valid_plants[i-1]:
            plant_pixels = np.where(labeled_plants == i)
            centroid = (np.mean(plant_pixels[0]), np.mean(plant_pixels[1]))
            centroids.append(centroid)

    return valid_count, centroids, plant_sizes[valid_plants]

def analyze_plot_rows(row_mask, plot_width_pixels=200, row_spacing_pixels=50):
    """
    Identify row 1 (r1) and row 2 (r2) within each plot

    Parameters:
    row_mask: binary mask of all rows
    plot_width_pixels: width of each experimental plot
    row_spacing_pixels: spacing between paired rows

    Returns:
    masks for r1 and r2 rows within plots
    """
    rows, cols = row_mask.shape

    # Find row centers (horizontal lines in the image)
    row_sums = np.sum(row_mask, axis=1)
    row_centers = np.where(row_sums > cols * 0.1)[0]  # Rows with significant coverage

    # Group rows into plots (every 2 rows = 1 plot)
    r1_mask = np.zeros_like(row_mask)
    r2_mask = np.zeros_like(row_mask)

    plot_boundaries = []
    current_plot_start = 0

    for i in range(0, len(row_centers), 2):
        if i + 1 < len(row_centers):
            r1_row = row_centers[i]
            r2_row = row_centers[i + 1]

            # Create masks for these rows
            r1_mask[max(0, r1_row-2):min(rows, r1_row+3), :] = 1
            r2_mask[max(0, r2_row-2):min(rows, r2_row+3), :] = 1

            plot_boundaries.append((current_plot_start, current_plot_start + plot_width_pixels))

    return r1_mask, r2_mask, plot_boundaries

def generate_statistics(bloom_mask, r1_mask, r2_mask, plot_boundaries, geotransform):
    """
    Generate per-row and per-plot statistics

    Parameters:
    bloom_mask: detected blooms
    r1_mask, r2_mask: row masks
    plot_boundaries: list of (start_col, end_col) for each plot
    geotransform: GDAL geotransform for coordinate conversion

    Returns:
    pandas DataFrame with statistics
    """
    stats = []

    for plot_idx, (start_col, end_col) in enumerate(plot_boundaries):
        # Extract plot region
        plot_blooms = bloom_mask[:, start_col:end_col]
        plot_r1 = r1_mask[:, start_col:end_col]
        plot_r2 = r2_mask[:, start_col:end_col]

        # Count blooms per row
        r1_blooms = np.sum(plot_blooms & plot_r1)
        r2_blooms = np.sum(plot_blooms & plot_r2)

        # Calculate coordinates
        x_min = geotransform[0] + start_col * geotransform[1]
        x_max = geotransform[0] + end_col * geotransform[1]
        y_min = geotransform[3] + (bloom_mask.shape[0]) * geotransform[5]
        y_max = geotransform[3]

        stats.append({
            'plot_id': plot_idx + 1,
            'r1_bloom_count': int(r1_blooms),
            'r2_bloom_count': int(r2_blooms),
            'total_blooms': int(r1_blooms + r2_blooms),
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max
        })

    return pd.DataFrame(stats)

def train_row_segmentation_model(training_images_dir, output_model_path):
    """
    Train machine learning model for row segmentation

    Parameters:
    training_images_dir: directory with labeled training images
    output_model_path: path to save trained model
    """
    print("Training row segmentation model...")

    # This would load training data and train a classifier
    # For now, create a simple placeholder model

    # Collect training features from labeled images
    all_features = []
    all_labels = []

    # Placeholder - in real implementation, load labeled training data
    # Features would include: NDVI stats, position, texture, etc.

    # Train random forest classifier
    if len(all_features) > 0:
        X_train, X_test, y_train, y_test = train_test_split(
            all_features, all_labels, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        print(classification_report(y_test, y_pred))

        # Save model
        import joblib
        joblib.dump(model, output_model_path)
        print(f"Model saved to {output_model_path}")
    else:
        print("No training data found. Please prepare labeled training images.")

def prepare_training_data():
    """
    Prepare training data structure for ML models

    This function creates the expected directory structure and documentation
    for collecting labeled training data.
    """
    print("""
    === ML Training Data Preparation ===

    To train the sunflower analysis models, you need labeled training data:

    1. ROW SEGMENTATION TRAINING:
       - Images with manually labeled row locations
       - Format: Binary masks where 1 = row, 0 = not row
       - Directory: training_data/row_masks/

    2. BLOOM DETECTION TRAINING:
       - Images with bloom location annotations
       - Format: Point shapefiles or polygon masks
       - Directory: training_data/bloom_annotations/

    3. PLANT COUNTING TRAINING:
       - Images with individual plant center points
       - Format: Point shapefiles marking plant locations
       - Directory: training_data/plant_points/

    4. PLOT BOUNDARY TRAINING:
       - Images with plot boundary polygons
       - Format: Polygon shapefiles defining plot extents
       - Directory: training_data/plot_boundaries/

    Each training image should have corresponding:
    - Original multispectral image
    - Vegetation indices (NDVI, EVCI, etc.)
    - Classified raster
    """)

def analyze_field_plots(input_dir=r"C:\Users\neil\Desktop\neil\work\bloom_outputs_qgis",
                       output_dir=r"C:\Users\neil\Desktop\neil\work\ml_analysis_results",
                       model_path="row_segmentation_model.pkl"):
    """
    Main function for complete ML-based field analysis

    Parameters:
    input_dir: directory with processed rasters
    output_dir: output directory for analysis results
    model_path: path to trained row segmentation model
    """
    print("=== Machine Learning Sunflower Field Analysis ===")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Find all classified rasters (indicating successfully processed images)
    classified_files = glob.glob(os.path.join(input_dir, "*_classified.tif"))

    all_stats = []

    print(f"Found {len(classified_files)} processed images to analyze")

    for classified_file in classified_files:
        basename = os.path.basename(classified_file)
        base_name = basename.replace('_classified.tif', '')  # Extract base name

        print(f"\nAnalyzing {base_name}...")

        print(f"\nAnalyzing {base_name}...")

        try:
            # Load required rasters
            ndvi_array, geotransform, projection = load_raster_as_array(
                os.path.join(input_dir, f"{base_name}_ndvi.tif"))
            evci_array, _, _ = load_raster_as_array(
                os.path.join(input_dir, f"{base_name}_evci.tif"))
            classified_array, _, _ = load_raster_as_array(
                os.path.join(input_dir, f"{base_name}_classified.tif"))

            # Segment rows
            if os.path.exists(model_path):
                row_mask = segment_rows(tif_file, model_path)
            else:
                # Fallback: use NDVI threshold for row detection
                row_mask = (ndvi_array > 0.3).astype(np.uint8)
                print(f"Using NDVI threshold for row detection (no trained model found)")

            # Separate rows into r1 and r2 within plots
            r1_mask, r2_mask, plot_boundaries = analyze_plot_rows(row_mask)

            # Detect blooms
            bloom_mask = detect_blooms(ndvi_array, evci_array, row_mask)

            # Count plants in each row
            r1_bloom_count, r1_centroids, r1_sizes = count_plants(bloom_mask & r1_mask)
            r2_bloom_count, r2_centroids, r2_sizes = count_plants(bloom_mask & r2_mask)

            # Generate statistics
            stats_df = generate_statistics(bloom_mask, r1_mask, r2_mask,
                                        plot_boundaries, geotransform)
            stats_df['image'] = base_name
            all_stats.append(stats_df)

            # Save analysis outputs
            np.savez(os.path.join(output_dir, f"{base_name}_analysis.npz"),
                    row_mask=row_mask,
                    r1_mask=r1_mask,
                    r2_mask=r2_mask,
                    bloom_mask=bloom_mask,
                    plot_boundaries=plot_boundaries)

            print(f"Completed analysis: {len(plot_boundaries)} plots, "
                  f"{r1_bloom_count + r2_bloom_count} total blooms detected")

        except Exception as e:
            print(f"Error analyzing {base_name}: {e}")

    # Combine all statistics
    if all_stats:
        combined_stats = pd.concat(all_stats, ignore_index=True)
        csv_path = os.path.join(output_dir, "field_analysis_summary.csv")
        combined_stats.to_csv(csv_path, index=False)
        print(f"\nAnalysis summary saved to {csv_path}")

        # Print summary
        print("\n=== ANALYSIS SUMMARY ===")
        print(combined_stats.describe())

    print(f"\nML analysis complete! Results saved to {output_dir}")

if __name__ == "__main__":
    # Check if running in QGIS
    if not QGIS_AVAILABLE:
        print("This script requires QGIS. Please run it from the QGIS Python console.")
        exit(1)

    # Example usage - modify paths as needed
    analyze_field_plots()
