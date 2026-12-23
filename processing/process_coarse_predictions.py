import os 
import pandas as pd
import numpy as np


def combo_label(row):
    """ 
    Build a readable label for each row based on which columns are active
    """
    active = [col for col in target_columns if row[col] == 1]
    if not active:
        return "None"
    return "+".join(active)

if __name__=='__main__':
    pred_path = "/path/to/insect_paper_europe/results/coarsesoundnet_predictions/ECOSS_test/wav/results.csv"
    # test_path = "/path/to/EuroInsectNet/test_with_location_metadata.csv"
    test_path = "/path/to/EuroInsectNet/test_with_predictions_and_meta.csv"

    df_pred = pd.read_csv(pred_path)
    df_test = pd.read_csv(test_path)
    target_columns = ["Anth", "Bio", "Geo"]
    THRESHOLD = 0.8

    assert set(df_pred["filename"]) == set(df_test["filename"])

    df_pred[target_columns] = (df_pred[target_columns] > THRESHOLD).astype(int)

    print(df_pred[target_columns].sum(axis=0))
    # print(df_pred[(df_pred["Anth"] == 1) & (df_pred["Geo"] == 1)].shape[0])

    # print(df_pred[df_pred["Anth"] == 1]["filename"].tolist()[:10])
    df_pred["combo"] = df_pred[target_columns].apply(combo_label, axis=1)

    combo_counts = df_pred["combo"].value_counts()
    print("\nCombination counts:")
    print(combo_counts)

    # --- Merge predicted columns into df_test ---
    pred_cols_to_add = target_columns + ["combo"]

    df_test_extended = df_test.merge(
        df_pred[["filename"] + pred_cols_to_add],
        on="filename",
        how="left",
        suffixes=("", "_pred")
    )

    print(df_test_extended.head())
    print(df_test_extended.shape)
    output_path = test_path.replace(".csv", f"_with_coarse_{THRESHOLD}.csv")
    df_test_extended.to_csv(output_path, index=False)
    print(f"\nSaved extended test csv to : {output_path}")