import os
import pandas as pd

# Paths
csv_file = "/path/to/insect_paper/test.csv"
base_path = "/path/to/insect_paper"  # prefix for filenames
target_dir = "/path/to/birdnet2/insects_european/test_ECOSS"

# Make sure target directory exists
os.makedirs(target_dir, exist_ok=True)

# Read CSV
df = pd.read_csv(csv_file)

# Loop through filenames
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