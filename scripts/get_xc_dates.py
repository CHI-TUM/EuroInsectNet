import os
import json
import pandas as pd

# --- Config ---
ROOT = "/path/to/xc_european" # root folder with species subfolders
CSV_PATH = os.path.join(ROOT, "filtered_one_hot.csv")    
OUTPUT_PATH = os.path.join(ROOT, "filtered_one_hot_with_dates.csv")

# --- Step 1: Build lookup dict: xc_id -> date ---
date_lookup = {}

for dirpath, dirnames, filenames in os.walk(ROOT):
    if "metadata.json" not in filenames:
        continue
    fpath = os.path.join(dirpath, "metadata.json")
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Handle both a single dict and a list of dicts
        records = data if isinstance(data, list) else [data]
        for record in records:
            xc_id = str(record.get("id", "")).strip()
            date = record.get("date", "").strip()
            if xc_id:
                date_lookup[xc_id] = date
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"Warning: could not parse {fpath}: {e}")

print(f"Loaded {len(date_lookup)} date entries from metadata.json files.")

# --- Step 2: Load CSV and extract XC-id from filename ---
df = pd.read_csv(CSV_PATH)

def extract_xc_id(filename):
    """Extract numeric ID from filenames like 'Arcyptera fusca/XC1017836.wav'"""
    basename = os.path.basename(filename)     # e.g. XC1017836.wav
    stem = os.path.splitext(basename)[0]      # e.g. XC1017836
    xc_id = stem.lstrip("XCxc").split("-")[0] # e.g. 1017836
    return xc_id

df["xc_id"] = df["filename"].apply(extract_xc_id)

# --- Step 3: Map dates ---
df["date"] = df["xc_id"].map(date_lookup)

missing = df["date"].isna().sum()
if missing:
    print(f"Warning: {missing} rows had no matching date in JSON files.")

# Drop helper column, insert date right after filename, save
df.drop(columns=["xc_id"], inplace=True)
cols = ["filename", "date"] + [c for c in df.columns if c not in ("filename", "date")]
df = df[cols]

df.to_csv(OUTPUT_PATH, index=False)
print(f"Saved to {OUTPUT_PATH}")