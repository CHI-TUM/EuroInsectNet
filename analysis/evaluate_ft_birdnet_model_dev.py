import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report


def bootstrap_f1_cis(y_true, y_pred_bin, target_names, n_bootstraps=1000, ci=95,
                      zero_division=0, seed=42, compute_per_class=True):
    """
    Bootstrap CI for macro F1 and weighted F1, computed from the exact same
    resampled rows each iteration so the macro CI stays consistent with any
    per-class CIs. Per-class CIs are optional (compute_per_class=False skips
    them and only returns macro/weighted CIs, which is faster).

    y_true, y_pred_bin: numpy arrays, shape (n_samples, n_classes)
    target_names: list of class names, in the same column order as the arrays

    Returns: (per_class_ci, macro_ci, weighted_ci)
      per_class_ci is {} when compute_per_class=False.
    """
    rng = np.random.default_rng(seed)
    n_samples = y_true.shape[0]

    per_class_scores = {name: [] for name in target_names} if compute_per_class else None
    macro_scores = []
    weighted_scores = []

    for _ in range(n_bootstraps):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        yt = y_true[idx]
        yp = y_pred_bin[idx]

        if compute_per_class:
            f1s = f1_score(yt, yp, average=None, zero_division=zero_division)
            for name, f1 in zip(target_names, f1s):
                per_class_scores[name].append(f1)
            macro_scores.append(np.mean(f1s))
        else:
            macro_scores.append(f1_score(yt, yp, average="macro", zero_division=zero_division))

        weighted_scores.append(f1_score(yt, yp, average="weighted", zero_division=zero_division))

    ci_low_pct = (100 - ci) / 2
    ci_high_pct = 100 - ci_low_pct

    if compute_per_class:
        per_class_ci = {
            name: (np.percentile(scores, ci_low_pct), np.percentile(scores, ci_high_pct))
            for name, scores in per_class_scores.items()
        }
    else:
        per_class_ci = {}

    macro_ci = (np.percentile(macro_scores, ci_low_pct), np.percentile(macro_scores, ci_high_pct))
    weighted_ci = (np.percentile(weighted_scores, ci_low_pct), np.percentile(weighted_scores, ci_high_pct))

    return per_class_ci, macro_ci, weighted_ci


target_columns = [
    'Arcyptera fusca', 'Cicadetta petryi', 'Pseudochorthippus parallelus', 'Tessellana tessellata',
    'Chorthippus apricarius', 'Nemobius sylvestris', 'Tettigettula pygmea', 'Omocestus rufipes',
    'Tibicina picta', 'Conocephalus fuscus', 'Euthystira brachyptera', 'Phaneroptera laticerca',
    'Tibicina nigronervosa', 'Gryllus bimaculatus', 'Pholidoptera griseoaptera',
    'Metrioptera saussuriana', 'Pholidoptera femorata', 'Roeseliana azami',
    'Myrmeleotettix maculatus', 'Cicadetta montana', 'Platycleis albopunctata',
    'Decticus albifrons', 'Tylopsis lilifolia', 'Chorthippus saulcyi', 'Cicada orni',
    'Polysarcus denticauda', 'Bicolorana bicolor', 'Tibicina corsica',
    'Eumodicogryllus bordigalensis', 'Omocestus viridulus', 'Tibicina haematodes',
    'Pteronemobius heydenii', 'Metrioptera buyssoni', 'Uromenus rugosicollis',
    'Omocestus raymondi', 'Ruspolia nitidula', 'Ephippiger diurnus',
    'Stenobothrus lineatus', 'Gryllus campestris', 'Metrioptera brachyptera',
    'Chorthippus dorsatus', 'Tibicina quadrisignata', 'Euchorthippus declivus',
    'Tettigettalna argentata', 'Euchorthippus elegantulus', 'Oecanthus pellucens',
    'Tettigonia viridissima', 'Tettigonia cantans', 'Lyristes plebejus',
    'Chorthippus jacobsi', 'Phaneroptera nana', 'Rhacocleis annulata',
    'Stenobothrus stigmaticus', 'Platycleis sabulosa', 'Chorthippus brunneus',
    'Gryllotalpa gryllotalpa', 'Isophya kraussii', 'Leptophyes punctatissima',
    'Chorthippus vagans', 'Decticus verrucivorus', 'Cicadetta cerdaniensis',
    'Chrysochraon dispar', 'Conocephalus dorsalis', 'Cicadetta cantilatrix',
    'Tibicina garricola', 'Cicada barbara', 'Cicadetta brevipennis',
    'Cicadatra atra', 'Dimissalna dimissa', 'Stethophyma grossum',
    'Phaneroptera falcata', 'Stauroderus scalaris', 'Chorthippus biguttulus',
    'Zeuneriana abbreviata', 'Roeseliana roeselii', 'Platycleis intermedia',
    'Chorthippus mollis', 'Yersinella raymondii', 'Sorapagus catalaunicus',
    'Gomphocerippus rufus', #'Silence', 'Buzz', 'Bird'
]

compute_CIs = True
compute_per_class_CIs = False
n_bootstraps = 1000
ci_level = 95

# All four dev.csv files that make up the new dev set
dev_csv_files = [
    "/path/to/insect_paper/dev.csv",
    "/path/to/insect_paper/buzz_samples/dev.csv",
    "/path/to/WABAD/dev.csv",
    "/path/to/Audios_Validation/dev.csv",
]

# TODO: point these at your dev-set inference results / symlink dir
# (analogous to the test_ECOSS ones used for test.csv)
root = "/path/to/birdnet2/insects_european/ECOSS_dev_autotune_inference_results"
remove_string = "/path/to/birdnet2/insects_european/dev_ECOSS/"

# Read + concatenate all dev.csv files, restricted to filename + the 80 species
# (this already drops Silence/Buzz/Bird since they're not in target_columns)
dev_dfs = []
for f in dev_csv_files:
    d = pd.read_csv(f)
    d = d[["filename"] + target_columns]
    dev_dfs.append(d)

df_test = pd.concat(dev_dfs, ignore_index=True)
df_test = df_test.rename(columns={"filename": "file"})

# If the same filename appears in more than one dev.csv, keep the first
# occurrence and warn, so it doesn't silently duplicate rows for that file
dupes = df_test["file"].duplicated(keep=False)
if dupes.any():
    print(f"Warning: {df_test.loc[dupes, 'file'].nunique()} filenames appear in more than one dev.csv; keeping first occurrence.")
    df_test = df_test.drop_duplicates(subset="file", keep="first")

print(df_test.shape)


dfs = []
# Get all the selection tables and bring them together in a dataframe
for dirpath, _, filenames in os.walk(root):
    for f in filenames:
        if f.endswith(".txt"):
            fp = os.path.join(dirpath, f)

            df = pd.read_csv(fp, sep="\t")
            df["file"] = df["Begin Path"].str.replace(remove_string, "")

            dfs.append(df)

if not dfs:
    raise ValueError(f"No .txt selection tables found under: {root}")

df_all = pd.concat(dfs, ignore_index=True)
print(df_all.shape)
df_filtered = df_all[df_all["Confidence"] > 0.5]
df_filtered = df_filtered[["file", "Common Name", "Confidence"]]
print("df_filtered: ", df_all.shape)

df_unique = (
    df_filtered
    .sort_values("Confidence", ascending=False)
    .drop_duplicates(subset=["file", "Common Name"])
    .reset_index(drop=True)
)
print(df_unique)

df_wide = (
    df_unique
    .assign(value=1)
    .pivot_table(
        index="file",
        columns="Common Name",
        values="value",
        fill_value=0
    )
    .reset_index()
)
print(df_wide)

# df_test["file"] = df_test["file"].apply(lambda x: x.split("/")[-1])

n_before = df_test["file"].nunique()
df_test["file"] = df_test["file"].apply(lambda x: x.split("/")[-1])
n_after = df_test["file"].nunique()

if n_after < n_before:
    print(
        f"Warning: {n_before - n_after} filename collisions introduced by "
        f"basename-only matching ({n_before} unique full paths -> {n_after} "
        f"unique basenames). Rows sharing a basename will be treated as the "
        f"same file when joined against the selection tables."
    )

df_wide = df_wide.set_index("file")
df_test = df_test.set_index("file")

df_test = df_test.sort_index()
df_wide = (
    df_wide
    .reindex(index=df_test.index, fill_value=0)
    .reindex(columns=target_columns, fill_value=0)
    .sort_index()
)

df_test[target_columns] = df_test[target_columns].fillna(0).astype(int)
df_wide[target_columns] = df_wide[target_columns].fillna(0).astype(int)
print(df_test.shape)
print(df_wide.shape)

for col in target_columns:
    prec = precision_score(df_test[col], df_wide[col])
    rec = recall_score(df_test[col], df_wide[col])
    f1 = f1_score(df_test[col], df_wide[col])
    print(f"{col} -- {prec:.3f} -- {rec:.3f} -- {f1:.3f}")

print(
    "Total F1-macro: ",
    f1_score(df_test[target_columns], df_wide[target_columns], average="macro", zero_division=0)
)
print(
    "Total F1-weighted: ",
    f1_score(df_test[target_columns], df_wide[target_columns], average="weighted", zero_division=0)
)
print(
    classification_report(
        df_test[target_columns],
        df_wide[target_columns],
        zero_division=0,
        digits=3
    )
)

if compute_CIs:
    y_true = df_test[target_columns].values
    y_pred_bin = df_wide[target_columns].values

    per_class_ci, macro_ci, weighted_ci = bootstrap_f1_cis(
        y_true, y_pred_bin, target_columns,
        n_bootstraps=n_bootstraps, ci=ci_level, zero_division=0,
        compute_per_class=compute_per_class_CIs
    )

    if compute_per_class_CIs:
        print(f"\n{ci_level}% CI for per-class F1 ({n_bootstraps} bootstraps):")
        for col in target_columns:
            lo, hi = per_class_ci[col]
            print(f"{col}: {lo:.3f} - {hi:.3f}")

    print(f"\n{ci_level}% CI for macro F1: {macro_ci[0]:.3f} - {macro_ci[1]:.3f}")
    print(f"{ci_level}% CI for weighted F1: {weighted_ci[0]:.3f} - {weighted_ci[1]:.3f}")