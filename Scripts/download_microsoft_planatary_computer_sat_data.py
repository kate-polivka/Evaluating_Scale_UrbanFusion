import json
import os
import requests
import time
from datetime import datetime, timedelta
import pystac_client
import planetary_computer as pc
from pystac_client.exceptions import APIError

# --- CONFIGURATION ---
INPUT_JSON = 'ithaca_train_metadata_local.json'  # Switch to utica_train_metadata.json as needed
OUTPUT_ROOT = 'satellite_matches'
DAYS_BUFFER = 30
MAX_CLOUDS = 10
RETRIES = 3

def safe_search(catalog, search_params, max_retries=RETRIES):
    """Attempt to search with retries specifically for 502/504 server errors."""
    for attempt in range(max_retries):
        try:
            search = catalog.search(**search_params)
            # Converting to list forces the API request to execute immediately
            return list(search.get_items())
        except Exception as e:
            # Check if it's a server-side error (502, 504, etc.)
            error_msg = str(e)
            if "502" in error_msg or "504" in error_msg:
                wait = (attempt + 1) * 10  # Incremental wait: 10s, 20s, 30s
                print(f"  [Server Error {error_msg[:3]}] Retrying in {wait}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
            else:
                # If it's a different error (e.g., 404 or auth), raise it
                print(f"  [Critical Error] {e}")
                raise e
    print(f"  [Failed] Could not reach server after {max_retries} attempts.")
    return []

def download_with_resume_and_backoff():
    # 1. Initialize the MPC Client
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )

    if not os.path.exists(INPUT_JSON):
        print(f"Error: {INPUT_JSON} not found.")
        return
        
    with open(INPUT_JSON, 'r') as f:
        observations = json.load(f)

    print(f"Synchronizing {len(observations)} observations...")

    for obs in observations:
        inat_id = str(obs['id'])
        
        # --- RESUME LOGIC: Check if files already exist ---
        point_dir = os.path.join(OUTPUT_ROOT, inat_id)
        b4_path = os.path.join(point_dir, f"{inat_id}_B04.tif")
        b8_path = os.path.join(point_dir, f"{inat_id}_B08.tif")

        if os.path.exists(b4_path) and os.path.exists(b8_path):
            continue 

        # --- PREPARE SEARCH PARAMETERS ---
        lat, lon = obs['latitude'], obs['longitude']
        date_str = obs['date']
        
        obs_date = datetime.fromisoformat(date_str)
        start_date = obs_date - timedelta(days=DAYS_BUFFER)
        end_date = obs_date + timedelta(days=DAYS_BUFFER)
        time_range = f"{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
        
        bbox = [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01]

        search_params = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": time_range,
            "query": {"eo:cloud_cover": {"lt": MAX_CLOUDS}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}]
        }

        print(f"Searching ID: {inat_id} | Window: {time_range}")

        # --- EXECUTE SAFE SEARCH ---
        items = safe_search(catalog, search_params)
        
        if not items:
            print(f"  Skipping {inat_id}: No clear images found in this window.")
            continue

        best_item = items[0]
        os.makedirs(point_dir, exist_ok=True)

        # --- DOWNLOAD BANDS ---
        for band, path in [("B04", b4_path), ("B08", b8_path)]:
            if os.path.exists(path):
                continue
                
            print(f"  Downloading {band}...")
            asset = best_item.assets[band]
            
            try:
                # Add a small timeout to the download request itself
                response = requests.get(asset.href, stream=True, timeout=30)
                if response.status_code == 200:
                    with open(path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                else:
                    print(f"  [Error] HTTP {response.status_code} during download.")
            except Exception as e:
                print(f"  [Download Failed] {e}")

    print("\nProcess complete. All matching data for this region has been synchronized.")

if __name__ == "__main__":
    download_with_resume_and_backoff()
