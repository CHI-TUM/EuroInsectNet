import os
import numpy as np
import pandas as pd

if __name__=='__main__':

    paths = {
        "base": "/path/to/insect_paper",
        "buzz": "/path/to/insect_paper/buzz_samples",
        "bird": "/path/to/WABAD",
        "validated": "/path/to/Audios_Validation",
        "xeno_canto": "/path/to/xc_european",
        "is459": "/path/to/InsectSet459",
    }

    dfs = []
    for k, v in paths.items():
        print(k)
        df = pd.read_csv(os.path.join(paths[k], "train.csv"))
        print(df.shape)
        print()
        dfs.append(df)

    df_total = pd.concat(dfs, axis=0)
    df_total = df_total.drop(columns="filename")

    species_counts = df_total.sum(axis=0)
    species_counts_df = (
        species_counts
        .rename("count")
        .rename_axis("species")
        .reset_index()
    )
    print(species_counts_df.shape)
    print(species_counts_df["count"].min())
    print(species_counts_df["count"].max())
    print(species_counts_df["count"].median())
    print(species_counts_df["count"].mean())

    species_counts_df.to_csv("./analysis/species_training_counts.csv", index=False)
