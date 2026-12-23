import os
import shutil
import pandas as pd


source_root = '/path/to/insect_paper/default'      
csv_path = '/path/to/insect_paper/test.csv'
dest_root = '/path/to/ECOSS-test'   

# load csv
df = pd.read_csv(csv_path)

# copy files
for clip_path in df['filename']:
    source_file = os.path.join(source_root, clip_path)
    dest_file = os.path.join(dest_root, clip_path)

    # Make sure the destination folder exists
    os.makedirs(os.path.dirname(dest_file), exist_ok=True)

    try:
        shutil.copy2(source_file, dest_file)
        print(f"Copied: {clip_path}")
    except FileNotFoundError:
        print(f"Missing: {clip_path}")
