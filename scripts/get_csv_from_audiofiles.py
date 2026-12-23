import os
import pandas as pd
from glob import glob

# xc_version = "xc_dominik"
xc_version = "xc_european"
root = f"/path/to/{xc_version}"
target_column = "species"

filepaths = glob(os.path.join(root, "default", "**", "*.mp3"), recursive=True) + \
            glob(os.path.join(root, "default", "**", "*.wav"), recursive=True)
print(filepaths[:5])
print(len(filepaths))
entries = []
for fp in filepaths:
    basename = fp.split("default/")[-1]
    species_name = basename.split("/")[0]
    print("\nBasename: ", basename)
    print("Species name: ", species_name)
    entries.append((basename, species_name))

# print("Dictionary: ", entries)
df = pd.DataFrame(entries, columns=["filename", target_column])
print(df.head(), df.shape)
print(df["species"].value_counts())
df.to_csv(os.path.join(root, "meta.csv"), index=False)

# Directly convert to one-hot encoding?
multilabel_df = df.groupby('filename')[target_column].apply(lambda x: x.unique()).reset_index()
multilabel_df = multilabel_df.explode(target_column)
# Create a binary indicator for each annotation
multilabel_df = multilabel_df.pivot_table(index='filename', columns=target_column, aggfunc='size', fill_value=0)
# Convert the DataFrame to binary (1 or 0)
multilabel_df[multilabel_df > 0] = 1
multilabel_df.reset_index(inplace=True)
print(multilabel_df.head(), multilabel_df.shape)
print(multilabel_df.iloc[:, 1:].sum(0))
multilabel_df.to_csv(os.path.join(root, "meta_one_hot.csv"), index=False)

