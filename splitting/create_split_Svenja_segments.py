import os
import pandas as pd
import random

GLOBAL_SEED = 2 # 2 is used for 1st and 2nd batch of Svenja's data; 1 was used for the old version with nocall-empty
random.seed(GLOBAL_SEED)

# Function to check missing species
def get_missing_species(df_split, species_list):
    missing_species = [s for s in species_list if df_split[s].sum() == 0]
    return missing_species


# root = "/path/to/insects_dominik" # Dominik's and Svenja's first annotation batch
# root = "/path/to/new_annotations" # Svenja's second annotation batch
# df = pd.read_csv(os.path.join(root, "segmented_metadata_processed_one_hot.csv")) # Svenja's data
# df_orig = pd.read_csv(os.path.join(root, "segmented_metadata_processed.csv")) # Svenja's data

# root = "/path/to/insects_thorn" # Thorn's
# df = pd.read_csv(os.path.join(root, "only_european_one_hot.csv")) # Thorn's data
# df_orig = pd.read_csv(os.path.join(root, "/path/to/insects_thorn/only_european.csv")) # Thorn's data

# root = "/path/to/WABAD" # WABAD
# df = pd.read_csv(os.path.join(root, "segmented_metadata_filtered_one_hot.csv")) # WABAD data
# df_orig = pd.read_csv(os.path.join(root, "segmented_metadata_filtered.csv")) # WABAD data

# root = "/path/to/Audios_Validation" # Validated data
# df = pd.read_csv(os.path.join(root, "df_european_one_hot.csv")) # Validated data
# df["orig"] = df["filename"].str.replace(r"_\d+\.\d+\.wav$", "", regex=True)

df_orig["segment_filepath"] = df_orig["segment_filepath"].str.replace(f"{root}/", "")
segment_to_orig = df_orig[["segment_filepath", "original_audio_filepath"]].drop_duplicates(subset=["segment_filepath"])
# print(df_orig.head())
# print(df_orig.shape)

df = df.merge(
    segment_to_orig,
    left_on="filename",
    right_on="segment_filepath",
    how="left"
)
df.rename(columns={"original_audio_filepath": "orig"}, inplace=True)
df.drop(columns=["segment_filepath"], inplace=True)
# print(df.head())
# print(df.shape)


species = set(df.columns[1:].tolist()) - set(["filename", "set", "orig", "class"])
print(df["orig"].loc[0])
# print(df["class"].loc[0])
print(df.shape)


# train_indices = []
# dev_indices = []
# test_indices = []
# for s in species:
#     filenames = list(df.loc[df[s] == 1, "orig"].unique())
#     random.seed(GLOBAL_SEED)
#     random.shuffle(filenames)

#     train_index = max(int(0.5*len(filenames)), 1)
#     dev_index = train_index + max(int(0.25*len(filenames)), 1)

#     train_files = filenames[:train_index]
#     train_indices += df.loc[df["orig"].isin(train_files)].index.tolist()

#     dev_files = filenames[train_index:dev_index]
#     dev_indices += df.loc[df["orig"].isin(dev_files)].index.tolist()

#     test_files = filenames[dev_index:]
#     test_indices += df.loc[df["orig"].isin(test_files)].index.tolist()

# test_indices = list(set(test_indices) - set(train_indices) - set(dev_indices))
# dev_indices = list(set(dev_indices) - set(train_indices) - set(test_indices))
# df_train = df.loc[train_indices].reset_index(drop=True)
# df_dev = df.loc[dev_indices].reset_index(drop=True)
# df_test = df.loc[test_indices].reset_index(drop=True)

train_indices = []
dev_indices = []
test_indices = []

# First collect test indices
test_orig_files = set()

for s in species:
    filenames = list(df.loc[df[s] == 1, "orig"].unique())
    random.seed(GLOBAL_SEED)
    random.shuffle(filenames)

    test_count = max(int(0.05 * len(filenames)), 1)
    test_files = filenames[:test_count]
    test_orig_files.update(test_files)

# Get all test indices (segments from selected orig files)
test_indices = df[df["orig"].isin(test_orig_files)].index.tolist()

# Now split the remaining data into train and dev
remaining_df = df.drop(index=test_indices).copy()

for s in species:
    filenames = list(remaining_df.loc[remaining_df[s] == 1, "orig"].unique())
    random.seed(GLOBAL_SEED)
    random.shuffle(filenames)

    train_count = max(int(0.95 * len(filenames)), 1)  # 95% train from remaining
    train_files = filenames[:train_count]
    dev_files = filenames[train_count:]

    train_indices += remaining_df.loc[remaining_df["orig"].isin(train_files)].index.tolist()
    dev_indices += remaining_df.loc[remaining_df["orig"].isin(dev_files)].index.tolist()

# Remove overlaps
train_indices = list(set(train_indices) - set(dev_indices))
dev_indices = list(set(dev_indices) - set(train_indices))

# Create final splits
df_train = df.loc[train_indices].reset_index(drop=True)
df_dev = df.loc[dev_indices].reset_index(drop=True)
df_test = df.loc[test_indices].reset_index(drop=True)




# Check for missing species in the test set
missing_in_test = get_missing_species(df_test, species)

# Move segments to include missing species in the test set
for s in missing_in_test:
    # Find segments in dev split that contain the missing species
    # candidates = df.loc[(df[s] == 1) & df.index.isin(train_indices + dev_indices)]
    candidates = df.loc[(df[s] == 1) & df.index.isin(train_indices)]
    if not candidates.empty:
        # Select a candidate group and add it to the test set
        group_to_move = candidates.iloc[0]["orig"]
        
        # Get indices of the selected group and move it to the test set
        indices_to_move = df.loc[df["orig"] == group_to_move].index.tolist()
        test_indices += indices_to_move
        
        # Remove moved indices from other sets
        train_indices = list(set(train_indices) - set(indices_to_move))
        dev_indices = list(set(dev_indices) - set(indices_to_move))

# Recreate train, dev, and test DataFrames with updated indices
df_train = df.loc[train_indices].reset_index(drop=True)
df_dev = df.loc[dev_indices].reset_index(drop=True)
df_test = df.loc[test_indices].reset_index(drop=True)


df_train["set"] = "train"
df_dev["set"] = "dev"
df_test["set"] = "test"
df = pd.concat((df_train, df_dev, df_test), ignore_index=True)
# print(df.head())
# exit()
print(df.groupby("orig")["set"].apply(lambda x: len(x.unique())).describe())

for s in sorted(species):
    perc_train = df_train[s].sum() / len(df_train)
    perc_dev = df_dev[s].sum() / len(df_dev)
    perc_test = df_test[s].sum() / len(df_test)
    print(f"{s} -- {df_train[s].sum()}({perc_train:.3%}) -- {df_dev[s].sum()}({perc_dev:.3%}) -- {df_test[s].sum()}({perc_test:.3%})")


# Check that there are no overlapping orig files in the other two sets
train_origs = set(df_train['orig'].values)
dev_origs = set(df_dev['orig'].values)
test_origs = set(df_test['orig'].values)
print("Common original files train - dev: ", train_origs.intersection(dev_origs))
print("Common original files train - test: ", train_origs.intersection(dev_origs))
print("Common original files dev - test: ", dev_origs.intersection(test_origs))

df_train = df_train.drop(columns=["set", "orig"])
df_dev = df_dev.drop(columns=["set", "orig"])
df_test = df_test.drop(columns=["set", "orig"])

df_train.to_csv(os.path.join(root, "train.v2.csv"), index=False)
df_dev.to_csv(os.path.join(root, "dev.v2.csv"), index=False)
df_test.to_csv(os.path.join(root, "test.v2.csv"), index=False)