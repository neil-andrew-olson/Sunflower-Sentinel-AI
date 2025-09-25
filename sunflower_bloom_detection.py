# Sunflower Bloom Detection Script for ArcGIS Pro
# This script implements the method for detecting sunflower blooms using EVCI and ISO classification
# Adapted from Olson et al. (2024) Agronomy Journal method for canopy analysis
#
# Instructions:
# 1. Open ArcGIS Pro and create a new project or open existing one
# 2. Update the workspace, orthomosaic, and output_folder paths below
# 3. Ensure your orthomosaic has 5 bands: Blue, Green, Red, RedEdge, NIR in that order
# 4. Run this script in the Python window or as a tool
# 5. After classification, visually inspect 'classified_iso.tif' to identify bloom class numbers
# 6. Update bloom_class variable if needed and re-run from step 3

import sys
try:
    import arcpy
    import numpy as np
    from scipy.cluster.vq import kmeans2
except ImportError as e:
    print("Error: Required modules not available. This script requires ArcGIS Pro with numpy and scipy.")
    print("Error:", e)
    sys.exit(1)
import os
import glob

# Check out extensions
if arcpy.CheckExtension("Spatial") == "Available":
    arcpy.CheckOutExtension("Spatial")
    print("Spatial Analyst extension checked out successfully.")
else:
    print("Spatial Analyst extension is not available. Some analyses may fail.")

if arcpy.CheckExtension("ImageAnalyst") == "Available":
    arcpy.CheckOutExtension("ImageAnalyst")
    print("Image Analyst extension checked out successfully.")
else:
    print("Image Analyst extension is not available. Classification may fail.")

# Enable overwrite for output files
arcpy.env.overwriteOutput = True

# Set workspace to project geodatabase
project_path = r"C:\Users\neil\Documents\ArcGIS\Projects\bloom\bloom.aprx"
project = arcpy.mp.ArcGISProject(project_path)

# Assuming the data is in the default geodatabase, or set to a specific one
workspace = project.defaultGeodatabase
arcpy.env.workspace = workspace

# Input parameters
input_folder = r"D:\21_MN\Outputs"  # Folder containing orthomosaic files
output_folder = r"C:\Users\neil\Desktop\neil\work\bloom_outputs"  # Where to save outputs

# Ensure output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Find all .tif files and filter for multispectral (5+ band) images
all_tif_files = glob.glob(os.path.join(input_folder, "*.tif"))
orthomosaic_names = []
for tif_file in all_tif_files:
    try:
        # Skip files that are already processed outputs (contain 'evci' or other derived names)
        basename = os.path.basename(tif_file).lower()
        if any(skip_word in basename for skip_word in ['evci', 'classified', 'bloom', 'singleparts']):
            print(f"Skipping derived file: {os.path.basename(tif_file)}")
            continue

        r = arcpy.Raster(tif_file)
        if r.bandCount >= 5:
            orthomosaic_names.append(tif_file)
            print(f"Found multispectral image with {r.bandCount} bands: {os.path.basename(tif_file)}")
        else:
            print(f"Skipping image with {r.bandCount} bands (requires 5+): {os.path.basename(tif_file)}")
    except Exception as e:
        print(f"Could not read {os.path.basename(tif_file)}: {e}")

print(f"Processing {len(orthomosaic_names)} multispectral orthomosaics...")

# Process each orthomosaic
for ortho_name in orthomosaic_names:
    print(f"Processing {ortho_name}...")

    # Define output names per orthomosaic
    base_name = os.path.basename(ortho_name).replace('.tif', '')
    evci_raster = os.path.join(output_folder, f"{base_name}_evci.tif")
    classified_raster = os.path.join(output_folder, f"{base_name}_classified_iso.tif")
    signature_file = os.path.join(output_folder, f"{base_name}_iso_signature.gsg")
    bloom_raster = os.path.join(output_folder, f"{base_name}_bloom_class_1.tif")  # Assuming class 1 for blooms, adjust as needed
    bloom_polygons = os.path.join(output_folder, f"{base_name}_bloom_polygons.shp")
    bloom_singleparts = os.path.join(output_folder, f"{base_name}_bloom_singleparts.shp")

    try:
        # Step 1: Calculate EVCI (Enhanced Vegetation Coloration Index)
        # EVCI = (NIR - Blue) / Red * Green
        # Assuming band order: 1=Blue, 2=Green, 3=Red, 4=RedEdge, 5=NIR (Micasense RedEdge MX)

        # Calculate EVCI (Enhanced Vegetation Coloration Index)
        # EVCI = (NIR - Blue) / Red * Green
        # Extract individual bands and compute the index
        nir = arcpy.Raster(ortho_name, 5)   # Band 5: NIR
        blue = arcpy.Raster(ortho_name, 1)  # Band 1: Blue
        red = arcpy.Raster(ortho_name, 3)   # Band 3: Red
        green = arcpy.Raster(ortho_name, 2) # Band 2: Green

        evci = (nir - blue) / red * green
        evci.save(evci_raster)

        print(f"EVCI calculated for {ortho_name}.")

        # Step 2: Unsupervised Classification using ArcGIS Image Analyst
        arcpy.ia.ClassifyRaster(
            evci_raster,      # in_raster
            classified_raster, # out_raster  
            "ISO_CLUSTER",    # method
            6                 # num_classes
        )

        print(f"Unsupervised classification completed for {ortho_name}.")

        # Step 3: Extract bloom class(es)
        # Note: You need to identify which class number corresponds to blooms
        # This may require manual inspection of the classified raster
        bloom_class = 1  # Update this based on visual inspection (e.g., 1, 2, 3, etc.)

        # Extract specific class
        arcpy.sa.Con(
            in_conditional_raster=classified_raster,
            in_true_raster_or_constant=bloom_class,
            in_false_raster_or_constant=0,
            out_raster=bloom_raster
        )

        print(f"Bloom class {bloom_class} extracted for {ortho_name}.")

        # Step 4: Convert raster to polygon
        arcpy.conversion.RasterToPolygon(
            in_raster=bloom_raster,
            out_polygon_features=bloom_polygons,
            simplify="NO_SIMPLIFY",
            raster_field="Value",
            create_multipart_features="MULTIPLE_OUTER_PART",
            max_vertices_per_feature=""
        )

        print(f"Bloom polygons created for {ortho_name}.")

        # Step 5: Optional - Multipart to Singlepart (if needed for individual bloom features)
        arcpy.management.MultipartToSinglepart(
            in_features=bloom_polygons,
            out_feature_class=bloom_singleparts
        )

        # Step 6: Calculate area and add to attribute table
        arcpy.management.CalculateGeometryAttributes(
            in_features=bloom_singleparts,
            geometry_property=[["AREA", "AREA"]],
            length_unit="",
            area_unit="SQUARE_METERS",
            coordinate_system=""
        )

        print(f"Bloom detection completed for {ortho_name}. Check output folder for results.")

    except arcpy.ExecuteError:
        print(f"Error processing {ortho_name}: {arcpy.GetMessages(2)}")
    except Exception as e:
        print(f"An error occurred processing {ortho_name}: {e}")

print("Script execution finished for all orthomosaics.")
print("Important: Visually inspect the classified rasters to ensure the correct class was selected for blooms.")
print("You may need to adjust the bloom_class variable and re-run.")
