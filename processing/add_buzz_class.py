import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def combine_dataframes(df_existing: pd.DataFrame, df_to_add: pd.DataFrame) -> pd.DataFrame:
    """
    df_existing: The already existing dataframe (e.g. train.csv).
    df_to_add: The dataframe which contains the buzz class and shall be added to df_existing. Joint filenames are taken care of as well.
    return: The combined dataframe which now also contains the buzz class. 
    """
    if "Buzz" not in df_existing.columns:
        df_existing["Buzz"] = 0
    # Set Buzz for the common samples to 1
    common_filenames = set(df_existing["filename"].values).intersection(df_to_add["filename"].values)
    df_existing.loc[df_existing["filename"].isin(common_filenames), "Buzz"] = 1
    # Remove the added entries from the new dataframe which is added later, to avoid duplicates
    df_to_add = df_to_add[~df_to_add["filename"].isin(common_filenames)].reset_index(drop=True)


    # Align columns
    for col in df_existing.columns:
        if col not in df_to_add.columns:
            df_to_add[col] = 0  # Add missing columns to the new filenames from the buzz dataframe

    # print(df_existing.head())
    # print(df_existing.shape)
    # print(df_existing["Buzz"].sum(0))
    # print("\n",df_to_add.head())
    # print(df_to_add.shape)
    # print(df_to_add["Buzz"].sum(0))

    # Ensure column order matches
    column_order = ([col for col in df_existing.columns if col not in {"Buzz", "set"}] + ["Buzz", "set"])  # Add 'Buzz' and 'set' at the end in the desired order
    df_existing = df_existing[column_order]
    df_to_add = df_to_add[column_order]

    # Combine the dataframes
    df_combined = pd.concat([df_existing, df_to_add], ignore_index=True)
    return df_combined



if __name__=='__main__':
    # root = "/path/to/insects/David_data/download"
    # df = pd.read_csv(os.path.join(root, "selected_audible_annotation_chunks_oldCodes.csv"))
    root = "/path/to/insects/David_data/batch1_different_sizes/download/3s/Audible"
    df = pd.read_csv(os.path.join(root, "selected_audible_annotation_chunks.csv"))
    num_samples = 300
    split_dir = "/path/to/insects/David_data/3s_run"

    # Select the buzz samples based on Hymenoptera and Diptera
    selection_column = "label_category"
    df = df[df[selection_column].isin(["Hymenoptera", "Diptera"])]
    print(df.shape)
    df["filename"] = df.apply(lambda x: f"{x['code_unique']}_split_{x['chunk_initial_time']}_{x['chunk_final_time']}.wav", axis=1)

    df = df.groupby('filename', as_index=False).agg({
        'label': lambda x: ', '.join(sorted(set(x))),
        'label_category': lambda x: ', '.join(sorted(set(x))),
        'annotation_exhaustive': 'first',
    })  # Combine all labels into a single string
    df["orig"] = df["filename"].apply(lambda x: x.split("_split_")[0])
    print(df.shape)
    df["original_label"] = df["label"]
    df["label"] = "Buzz"

    print(df["annotation_exhaustive"].value_counts())
    # df_exhaustive = df[df["annotation_exhaustive"] == "oui"]
    # df_non_exhaustive = df[df["annotation_exhaustive"] == "non"]
    # remaining_sample_num = min(abs(num_samples - len(df_exhaustive)), len(df_exhaustive) + len(df_non_exhaustive))
    # print("Remaining needed sample number: ", remaining_sample_num)
    # df = pd.concat([df_non_exhaustive.sample(n=remaining_sample_num, random_state=42), df_exhaustive.sample(frac=1, random_state=42)], axis=0)

    # Assign the already existing 'orig' codes to the respective (train, dev, or test) set
    # df_current_train = pd.read_csv("train.v2.csv")
    df_current_train = pd.read_csv(os.path.join(split_dir, "train.csv"))
    df_current_train['filename'] = df_current_train['filename'].str.replace("segment", "split") 
    # df_current_dev = pd.read_csv("dev.v2.csv")
    df_current_dev = pd.read_csv(os.path.join(split_dir, "dev.csv"))
    df_current_dev['filename'] = df_current_dev['filename'].str.replace("segment", "split")
    # df_current_test = pd.read_csv("test.v2.csv")
    df_current_test = pd.read_csv(os.path.join(split_dir, "test.csv"))
    df_current_test['filename'] = df_current_test['filename'].str.replace("segment", "split")
    df_combined = pd.concat([
        df_current_train[["orig", "set"]],
        df_current_dev[["orig", "set"]],
        df_current_test[["orig", "set"]],
    ], ignore_index=True)
    # Create a dictionary for quick lookup of 'set' by 'orig'
    orig_to_set = dict(zip(df_combined['orig'], df_combined['set']))
    df['set'] = df['orig'].map(orig_to_set).fillna('unassigned')

    # # Assign the unassigned samples to train, dev, test
    # train_size = int(len(df) * 0.7)
    # dev_size = int(len(df) * 0.15)
    # test_size = len(df) - train_size - dev_size

    # # Calculate current counts
    # current_counts = df['set'].value_counts()
    # current_train_size = current_counts.get('train', 0)
    # current_dev_size = current_counts.get('dev', 0)
    # current_test_size = current_counts.get('test', 0)
    
    # # Calculate required samples for each set
    # train_needed = train_size - current_train_size
    # dev_needed = dev_size - current_dev_size
    # test_needed = test_size - current_test_size
    # print(train_needed)
    # print(dev_needed)
    # print(test_needed)

    # Assign the unassigned "orig" samples to the train, dev, test set
    unassigned_samples = df[df["set"] == "unassigned"]

    ##### Do it with groups instead of individual samples
    # Shuffle the unassigned samples at the group level (by 'orig')
    unassigned_groups = unassigned_samples.groupby("orig", as_index=False).first()
    unassigned_groups = unassigned_groups.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split the groups into exhaustive and non-exhaustive
    df_exhaustive_groups = unassigned_groups[unassigned_groups["annotation_exhaustive"] == "oui"]
    df_non_exhaustive_groups = unassigned_groups[unassigned_groups["annotation_exhaustive"] == "non"]

    # Shuffle the exhaustive and non-exhaustive groups
    df_exhaustive_groups = df_exhaustive_groups.sample(frac=1, random_state=42).reset_index(drop=True)
    df_non_exhaustive_groups = df_non_exhaustive_groups.sample(frac=1, random_state=42).reset_index(drop=True)

    # Combine the groups back for consistent assignment
    all_groups = pd.concat([df_exhaustive_groups, df_non_exhaustive_groups], axis=0).reset_index(drop=True)

    # Target sizes for train, dev, and test
    total_groups = len(unassigned_groups)
    train_target = int(total_groups * 0.7)
    dev_target = int(total_groups * 0.15)
    test_target = total_groups - train_target - dev_target

    # Assign the groups to test, dev, and train
    test_groups = all_groups.iloc[:test_target]
    dev_groups = all_groups.iloc[test_target:test_target + dev_target]
    train_groups = all_groups.iloc[test_target + dev_target:]

    # Flatten the groups back to the original samples
    df_test = unassigned_samples[unassigned_samples["orig"].isin(test_groups["orig"])]
    df_test["set"] = "test"

    df_dev = unassigned_samples[unassigned_samples["orig"].isin(dev_groups["orig"])]
    df_dev["set"] = "dev"

    df_train = unassigned_samples[unassigned_samples["orig"].isin(train_groups["orig"])]
    df_train["set"] = "train"

    # Combine the new assignments
    df = pd.concat([
        df[df["set"] != "unassigned"],  # Keep already assigned samples
        df_train, df_dev, df_test       # Add newly assigned samples
    ], axis=0).reset_index(drop=True)

    # Ensure no overlaps between sets
    assert set(df[df["set"] == "train"]["orig"]).isdisjoint(df[df["set"] == "dev"]["orig"]), "Train and Dev sets intersect!"
    assert set(df[df["set"] == "train"]["orig"]).isdisjoint(df[df["set"] == "test"]["orig"]), "Train and Test sets intersect!"
    assert set(df[df["set"] == "dev"]["orig"]).isdisjoint(df[df["set"] == "test"]["orig"]), "Dev and Test sets intersect!"

    df_train = df[df["set"] == "train"]
    df_dev = df[df["set"] == "dev"]
    df_test = df[df["set"] == "test"]

    print("\nTrain: ", df_train.shape)
    print("Dev: ", df_dev.shape)
    print("Test: ", df_test.shape)
    print("Concatenated: ", df.shape)
    df.to_csv(os.path.join(root, "buzz_samples.csv"), index=False)


    ### Now add the dataframe to the already existing dataframe

    df = df[["filename", "orig", "annotation_exhaustive", "label", "set"]]
    # Rename label column to get a sort of one-hot encoded version with the new class
    df.rename(columns={"label": "Buzz"}, inplace=True)
    df["Buzz"] = 1
    
    split_to_var = {
        "train": df_current_train,
        "dev": df_current_dev,
        "test": df_current_test
    }
    for split in ["train", "dev", "test"]:
        print(f"\n--- Set: {split} ---")
        df_existing = split_to_var[split]
        df_to_add = df[df["set"] == split]

        # Combine the dataframes
        df_combined = combine_dataframes(df_existing=df_existing, df_to_add=df_to_add)
        print("\nCombined:")
        print(df_combined.head())
        print(df_combined.shape)
        print(df_combined["Buzz"].sum())
        # df_combined.to_csv(f"{split}.v3.csv", index=False)
        df_combined.to_csv(os.path.join(root, f"{split}_withBuzz.csv"), index=False)


