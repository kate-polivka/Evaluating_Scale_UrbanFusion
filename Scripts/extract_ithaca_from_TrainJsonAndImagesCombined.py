import json
import os
import shutil

# --- CONFIGURATION ---
# Coordinates for Ithaca, NY
MIN_LAT, MAX_LAT = 42.41, 42.48
MIN_LON, MAX_LON = -76.55, -76.45

# File paths
INPUT_MASTER_JSON = 'train.json'  # Your original iNat file
ITHACA_JSON_METADATA = 'ithaca_train_metadata.json'
ITHACA_IMAGE_DIR = 'ithaca_images'
BASE_SOURCE_DIR = '.' # Directory where 'train/' folder sits

def process_ithaca_data():
    # 1. Filter the JSON for Ithaca region
    print(f"Reading {INPUT_MASTER_JSON}...")
    with open(INPUT_MASTER_JSON, 'r') as f:
        data = json.load(f)
    
    all_images = data.get('images', [])
    ithaca_objects = []
    
    for img in all_images:
        lat, lon = img.get('latitude'), img.get('longitude')
        if lat and lon:
            if (MIN_LAT <= lat <= MAX_LAT) and (MIN_LON <= lon <= MAX_LON):
                ithaca_objects.append(img)
    
    print(f"Found {len(ithaca_objects)} images in the Ithaca bounding box.")

    # 2. Create directory and move files
    if not os.path.exists(ITHACA_IMAGE_DIR):
        os.makedirs(ITHACA_IMAGE_DIR)

    final_metadata = []
    for img in ithaca_objects:
        original_rel_path = img['file_name']
        source_path = os.path.join(BASE_SOURCE_DIR, original_rel_path)
        
        # New filename using ID to keep it clean
        file_ext = os.path.splitext(original_rel_path)[1]
        new_name = f"{img['id']}{file_ext}"
        dest_path = os.path.join(ITHACA_IMAGE_DIR, new_name)
        
        try:
            shutil.copy2(source_path, dest_path)
            # Update the object with the NEW local path
            img['file_name'] = dest_path
            final_metadata.append(img)
        except FileNotFoundError:
            continue # Skip if file is missing from your local drive

    # 3. Save the new Ithaca-specific JSON
    with open(ITHACA_JSON_METADATA, 'w') as f:
        json.dump(final_metadata, f, indent=4)
    
    print(f"Success! {len(final_metadata)} images copied to {ITHACA_IMAGE_DIR}")
    print(f"Metadata saved to {ITHACA_JSON_METADATA}")

if __name__ == "__main__":
    process_ithaca_data()
