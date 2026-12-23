import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --- Config ---
ROOT = "/path/to/xc_european"
INPUT_CSV = os.path.join(ROOT, "filtered_one_hot_with_dates.csv")
TRAIN_CSV = os.path.join(ROOT, "train.csv")
TEST_CSV  = os.path.join(ROOT, "test.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- Load ---
df = pd.read_csv(INPUT_CSV)

# Fill missing dates with the filename so they don't get grouped together
df["date"] = df["date"].fillna(df["filename"])

# --- Group-aware split: same date stays in same split ---
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
groups = df["date"]

train_idx, test_idx = next(splitter.split(df, groups=groups))

train_df = df.iloc[train_idx].drop(columns=["date"])
test_df  = df.iloc[test_idx].drop(columns=["date"])

# --- Save ---
train_df.to_csv(TRAIN_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

print(f"Train: {len(train_df)} samples")
print(f"Test:  {len(test_df)} samples")

# Sanity check: no date overlap
train_dates = set(df.iloc[train_idx]["date"])
test_dates  = set(df.iloc[test_idx]["date"])
overlap = train_dates & test_dates
print(f"Date overlap between splits: {len(overlap)} (should be 0)")