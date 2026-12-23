import os
import pandas as pd

# Paths
datasets = [
    ("/path/to/insect_paper/dev.csv",
     "/path/to/insect_paper"),
    ("/path/to/insect_paper/buzz_samples/dev.csv",
     "/path/to/insect_paper/buzz_samples"),
    ("/path/to/WABAD/dev.csv",
     "/path/to/WABAD"),
    ("/path/to/Audios_Validation/dev.csv",
     "/path/to/Audios_Validation"),
]

target_dir = "/path/to/birdnet2/insects_european/dev_ECOSS"

# Make sure target directory exists
os.makedirs(target_dir, exist_ok=True)

# Loop through filenames
for csv_file, base_path in datasets:
    if not os.path.exists(csv_file):
        print("Skipping missing csv: ", csv_file)
        continue
    
    df = pd.read_csv(csv_file)

    for fname in df["filename"]:
        source = os.path.join(base_path, "default", fname)
        target = os.path.join(target_dir, os.path.basename(fname))

        try:
            # Create symlink (skip if already exists)
            if not os.path.exists(target):
                os.symlink(source, target)
                print(f"Linked: {target}")
            else:
                print(f"Exists: {target}")
        except Exception as e:
            print(f"Error with {fname}: {e}")