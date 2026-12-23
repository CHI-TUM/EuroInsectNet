"Script to filter only the regions specified from WABAD"

import os
import pandas as pd

path = "/path/to/WABAD/pooled_annotations.csv"
df = pd.read_csv(path)
regions = ["COU", "HAG", "HAR", "SCHF", "SCHG"]

df = df[df["Site"].isin(regions)]
print(df.head())
print(df.shape)
print("Number of recordings: ", len(df["Recording"].unique()))

print("Species: ", df["Species"].unique())
print("Num species: ", len(df["Species"].unique()))
df = df.rename(columns={"Recording": "filename"})
df["filename"] = "/path/to/WABAD/recordings/" + df["filename"]

df.to_csv("/path/to/WABAD/pooled_annotations_filtered.csv", index=False)