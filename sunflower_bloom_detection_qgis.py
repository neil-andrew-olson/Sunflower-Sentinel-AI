#!/usr/bin/env python3
"""
Sunflower Bloom Detection Script for QGIS
Implements the Olson et al. (2024) method using PyQGIS and GDAL

This script calculates multiple vegetation indices and performs unsupervised
classification for sunflower bloom detection across multiple orthomosaics.

Requirements:
- QGIS 3.x with Python support (includes GDAL, NumPy, SciPy)
- scikit-learn (optional, for improved classification performance)

IMPORTANT: This script must be run FROM WITHIN QGIS, not from command line!

Usage:
1. Open QGIS
2. Go to Plugins → Python Console (or press Ctrl+Alt+P)
3. In the console, run: exec(open('sunflower_bloom_detection_qgis.py').read())
4. Then run: process_sunflower_blooms()

Do NOT run this script with system Python - it requires QGIS's Python environment
which includes GDAL and other geospatial libraries.
"""

import os
import glob
import numpy as np
from scipy.cluster.vq import kmeans2

# Check if running in QGIS
try:
    import qgis
    QGIS_AVAILABLE = True
except ImportError:
    QGIS_AVAILABLE = False

if not QGIS_AVAILABLE:
    print("=" * 60)
    print("ERROR: This script must be run from within QGIS!")
    print("=" * 60)
    print("QGIS includes GDAL and all required libraries.")
    print()
    print("To run this script:")
    print("1. Open QGIS")
    print("2. Plugins → Python Console")
    print("3. exec(open('sunflower_bloom_detection_qgis.py').read())")
    print("4. process_sunflower_blooms()")
    print()
    print("Do NOT run from command line - GDAL is not available there.")
    exit(1)

from osgeo import gdal, gdalconst

# Try to import sklearn for classification
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    print("scikit-learn not available. Using scipy for classification.")
    SKLEARN_AVAILABLE = False

def calculate_vegetation_indices(red, nir, blue, green):
    """
    Calculate multiple vegetation indices from multispectral bands

    Parameters:
    red, nir, blue, green: numpy arrays of band data

    Returns:
    dict of vegetation indices with NaN/inf values handled
    """
    indices = {}

    # EVCI (Enhanced Vegetation Coloration Index) - Olson et al. 2024
    # EVCI = (NIR - Blue) / Red * Green
    with np.errstate(divide='ignore', invalid='ignore'):
        evci = np.where(red != 0, (nir - blue) / red * green, 0)
    evci = np.nan_to_num(evci, nan=0, posinf=1, neginf=-1)
    indices['EVCI'] = evci

    # NDVI (Normalized Difference Vegetation Index)
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (nir - red) / (nir + red)
    ndvi = np.nan_to_num(ndvi, nan=0, posinf=1, neginf=-1)
    indices['NDVI'] = ndvi

    # SAVI (Soil-Adjusted Vegetation Index) - L=0.5
    with np.errstate(divide='ignore', invalid='ignore'):
        savi = ((nir - red) / (nir + red + 0.5)) * 1.5
    savi = np.nan_to_num(savi, nan=0, posinf=1, neginf=-1)
    indices['SAVI'] = savi

    # ARVI (Atmospherically Resistant Vegetation Index)
    with np.errstate(divide='ignore', invalid='ignore'):
        arvi = (nir - (2 * red - blue)) / (nir + (2 * red - blue))
    arvi = np.nan_to_num(arvi, nan=0, posinf=1, neginf=-1)
    indices['ARVI'] = arvi

    # EVI (Enhanced Vegetation Index)
    with np.errstate(divide='ignore', invalid='ignore'):
        evi = 2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))
    evi = np.nan_to_num(evi, nan=0, posinf=1, neginf=-1)
    indices['EVI'] = evi

    # GNDVI (Green Normalized Difference Vegetation Index)
    with np.errstate(divide='ignore', invalid='ignore'):
        gndvi = (nir - green) / (nir + green)
    gndvi = np.nan_to_num(gndvi, nan=0, posinf=1, neginf=-1)
    indices['GNDVI'] = gndvi

    return indices

def load_multispectral_raster(file_path):
    """
    Load multispectral raster and return band arrays

    Parameters:
    file_path: path to the multispectral TIFF

    Returns:
    dict with band arrays and metadata
    """
    dataset = gdal.Open(file_path, gdalconst.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Could not open {file_path}")

    # Get raster info
    cols = dataset.RasterXSize
    rows = dataset.RasterYSize
    bands = dataset.RasterCount
    geotransform = dataset.GetGeoTransform()
    projection = dataset.GetProjection()

    print(f"Loading {os.path.basename(file_path)}: {cols}x{rows} pixels, {bands} bands")

    # Load bands (assuming Micasense RedEdge order: Blue, Green, Red, NIR, possibly RedEdge)
    band_data = {}
    band_names = ['Blue', 'Green', 'Red', 'RedEdge', 'NIR']

    for i in range(min(bands, len(band_names))):
        band = dataset.GetRasterBand(i + 1)  # GDAL bands are 1-indexed
        data = band.ReadAsArray().astype(np.float32)
        # Convert to reflectance if needed (assuming data is in 0-65535 range for 16-bit)
        if data.max() > 1.0:
            data = data / 65535.0
        band_data[band_names[i]] = data
        print(f"  Band {i+1} ({band_names[i]}): {data.min():.3f} - {data.max():.3f}")

    dataset = None  # Close dataset

    return {
        'bands': band_data,
        'cols': cols,
        'rows': rows,
        'geotransform': geotransform,
        'projection': projection
    }

def perform_kmeans_classification(data, n_clusters=6, seed=42):
    """
    Perform k-means clustering on raster data

    Parameters:
    data: 2D numpy array (flattened valid pixels)
    n_clusters: number of clusters
    seed: random seed for reproducibility

    Returns:
    cluster labels for all valid pixels
    """
    print(f"Performing k-means clustering with {n_clusters} clusters on {data.shape[0]} pixels...")

    if SKLEARN_AVAILABLE:
        # Use scikit-learn for better performance
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(data)
        centroids = kmeans.cluster_centers_
    else:
        # Fallback to scipy
        centroids, labels = kmeans2(data, n_clusters, minit='++', seed=seed)

    print(f"Clustering completed. Centroids shape: {centroids.shape}")
    return labels

def save_raster(output_path, data, geotransform, projection, nodata_value=-9999):
    """
    Save numpy array as GeoTIFF

    Parameters:
    output_path: output file path
    data: 2D numpy array
    geotransform: GDAL geotransform
    projection: WKT projection string
    nodata_value: nodata value
    """
    driver = gdal.GetDriverByName('GTiff')
    rows, cols = data.shape

    out_dataset = driver.Create(output_path, cols, rows, 1, gdal.GDT_Float32)
    out_dataset.SetGeoTransform(geotransform)
    out_dataset.SetProjection(projection)

    out_band = out_dataset.GetRasterBand(1)
    out_band.WriteArray(data)
    out_band.SetNoDataValue(nodata_value)

    out_dataset.FlushCache()
    out_dataset = None

    print(f"Saved raster to {output_path}")

def process_single_raster(raster_path, output_dir):
    """
    Process a single multispectral raster for bloom detection

    Parameters:
    raster_path: path to input raster
    output_dir: output directory
    """
    base_name = os.path.splitext(os.path.basename(raster_path))[0]
    print(f"\nProcessing {base_name}...")

    try:
        # Load raster data
        raster_data = load_multispectral_raster(raster_path)

        # Extract band arrays
        bands = raster_data['bands']
        if 'NIR' not in bands or 'Red' not in bands:
            print(f"Skipping {base_name} - missing required NIR/Red bands")
            return

        nir = bands['NIR']
        red = bands['Red']
        blue = bands.get('Blue', np.zeros_like(red))  # Default to zeros if missing
        green = bands.get('Green', np.zeros_like(red))

        # Calculate vegetation indices
        indices = calculate_vegetation_indices(red, nir, blue, green)

        # Save all vegetation indices
        for index_name, index_data in indices.items():
            output_path = os.path.join(output_dir, f"{base_name}_{index_name.lower()}.tif")
            save_raster(output_path, index_data, raster_data['geotransform'], raster_data['projection'])

        # Use NDVI for classification (better vegetation discrimination)
        ndvi = indices['NDVI']

        # Prepare data for clustering (flatten and remove NaN)
        valid_mask = ~np.isnan(ndvi)
        ndvi_valid = ndvi[valid_mask].reshape(-1, 1)

        if ndvi_valid.shape[0] == 0:
            print(f"No valid NDVI data for {base_name}")
            return

        # Perform k-means clustering
        labels = perform_kmeans_classification(ndvi_valid, n_clusters=6)

        # Reconstruct classified image
        classified = np.full_like(ndvi, np.nan, dtype=np.uint8)
        classified[valid_mask] = labels

        # Save classified raster
        classified_path = os.path.join(output_dir, f"{base_name}_classified.tif")
        save_raster(classified_path, classified.astype(np.float32),
                   raster_data['geotransform'], raster_data['projection'], nodata_value=np.nan)

        print(f"Completed processing {base_name}")

    except Exception as e:
        print(f"Error processing {raster_path}: {e}")

def process_sunflower_blooms(input_dir=r"D:\21_MN\Outputs", output_dir=r"C:\Users\neil\Desktop\neil\work\bloom_outputs_qgis"):
    """
    Main function to process all sunflower bloom detection

    Parameters:
    input_dir: directory containing multispectral rasters
    output_dir: output directory for results
    """
    print("=== Sunflower Bloom Detection using QGIS/Python ===")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Find all TIFF files
    tif_files = glob.glob(os.path.join(input_dir, "*.tif"))
    print(f"Found {len(tif_files)} TIFF files")

    # Filter for multispectral images (5+ bands) and skip derived files
    multispectral_files = []
    for tif_file in tif_files:
        basename = os.path.basename(tif_file).lower()

        # Skip derived files - comprehensive filtering for all vegetation indices
        skip_words = ['evci', 'classified', 'bloom', 'singleparts', 'ndvi', 'savi', 'arvi', 'evi', 'gndvi']
        if any(skip_word in basename for skip_word in skip_words):
            print(f"Skipping derived file: {os.path.basename(tif_file)}")
            continue

        try:
            dataset = gdal.Open(tif_file, gdalconst.GA_ReadOnly)
            if dataset and dataset.RasterCount >= 5:
                multispectral_files.append(tif_file)
                print(f"Found multispectral image ({dataset.RasterCount} bands): {os.path.basename(tif_file)}")
            elif dataset:
                print(f"Skipping {os.path.basename(tif_file)} - only {dataset.RasterCount} bands")
            dataset = None
        except Exception as e:
            print(f"Could not read {tif_file}: {e}")

    print(f"\nProcessing {len(multispectral_files)} multispectral images...")

    # Process each multispectral raster
    for raster_path in multispectral_files:
        process_single_raster(raster_path, output_dir)

    print(f"\nProcessing complete! Results saved to {output_dir}")
    print("\nGenerated outputs for each image:")
    print("- EVCI (Enhanced Vegetation Coloration Index)")
    print("- NDVI (Normalized Difference Vegetation Index)")
    print("- SAVI (Soil-Adjusted Vegetation Index)")
    print("- ARVI (Atmospherically Resistant Vegetation Index)")
    print("- EVI (Enhanced Vegetation Index)")
    print("- GNDVI (Green Normalized Difference Vegetation Index)")
    print("- Classified raster (unsupervised k-means with 6 classes)")

if __name__ == "__main__":
    # Run the main processing function
    process_sunflower_blooms()
