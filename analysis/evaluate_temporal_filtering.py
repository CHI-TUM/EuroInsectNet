"""
Evaluate species-detection performance (precision, recall, F1) by comparing
ground-truth columns (e.g. "Chorthippus.mollis") against their prediction
columns ("Chorthippus.mollis_pred") and temporally-filtered prediction
columns ("Chorthippus.mollis_temporally_filtered").

Each species column in the CSV is a binary indicator (0/1), so this is
essentially a multi-label classification problem: one binary
precision/recall/F1 score per species/label, computed independently.

Usage:
    python evaluate_temporal_filtering.py your_file.csv
"""

import sys
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

# ---- Non-species metadata columns to ignore when detecting species columns ----
METADATA_COLS = {
    "filename", "recording_file_name", "country_code", "region",
    "commune", "latitude", "longitude", "recorder",
}

PRED_SUFFIX = "_pred"
FILTERED_SUFFIX = "_temporally_filtered"


def get_species_columns(df: pd.DataFrame) -> list:
    """Return the list of ground-truth species/label columns.

    These are columns that are NOT metadata, and do NOT end in
    '_pred' or '_temporally_filtered' (i.e. the 'plain' columns).
    """
    species_cols = []
    for col in df.columns:
        if col in METADATA_COLS:
            continue
        if col.endswith(PRED_SUFFIX) or col.endswith(FILTERED_SUFFIX):
            continue
        species_cols.append(col)
    return species_cols


def evaluate(df: pd.DataFrame, species_cols: list) -> pd.DataFrame:
    rows = []

    for species in species_cols:
        pred_col = f"{species}{PRED_SUFFIX}"
        filt_col = f"{species}{FILTERED_SUFFIX}"

        y_true = df[species].astype(int)

        row = {"species": species, "n_positive_true": int(y_true.sum())}

        # --- raw predictions ---
        if pred_col in df.columns:
            y_pred = df[pred_col].astype(int)
            row["precision_pred"] = precision_score(y_true, y_pred, zero_division=0)
            row["recall_pred"] = recall_score(y_true, y_pred, zero_division=0)
            row["f1_pred"] = f1_score(y_true, y_pred, zero_division=0)
        else:
            row["precision_pred"] = row["recall_pred"] = row["f1_pred"] = None

        # --- temporally filtered predictions ---
        if filt_col in df.columns:
            y_filt = df[filt_col].astype(int)
            row["precision_filtered"] = precision_score(y_true, y_filt, zero_division=0)
            row["recall_filtered"] = recall_score(y_true, y_filt, zero_division=0)
            row["f1_filtered"] = f1_score(y_true, y_filt, zero_division=0)
        else:
            row["precision_filtered"] = row["recall_filtered"] = row["f1_filtered"] = None

        rows.append(row)

    return pd.DataFrame(rows)


# def find_zero_or_undefined_species(df: pd.DataFrame, species_cols: list, suffix: str) -> list:
#     """Identify species whose precision/recall/F1 for the given suffix
#     ('_pred' or '_temporally_filtered') are either all zero (0.000) or
#     undefined (NaN / column missing). These are dropped before computing
#     overall micro/macro scores.
#     """
#     zero_or_none = []

#     for species in species_cols:
#         pred_col = f"{species}{suffix}"

#         if pred_col not in df.columns:
#             zero_or_none.append(species)
#             continue

#         y_true = df[species].astype(int)
#         y_pred = df[pred_col]

#         # column exists but contains NaNs (e.g. not computed / missing) -> undefined
#         if y_pred.isna().any():
#             zero_or_none.append(species)
#             continue

#         y_pred = y_pred.astype(int)

#         precision = precision_score(y_true, y_pred, zero_division=0)
#         recall = recall_score(y_true, y_pred, zero_division=0)
#         f1 = f1_score(y_true, y_pred, zero_division=0)

#         if precision == 0.0 and recall == 0.0 and f1 == 0.0:
#             zero_or_none.append(species)

#     return zero_or_none


def overall_scores(df: pd.DataFrame, species_cols: list, suffix: str) -> dict:
    """Compute macro/weighted averaged precision/recall/F1 across ALL species
    at once (treating the set of species columns as a multi-label problem),
    after dropping species whose scores are all zero or undefined (NaN)."""

    # excluded = find_zero_or_undefined_species(df, species_cols, suffix)
    # print(f"\nSpecies excluded before computing overall metrics for '{suffix}' "
    #       f"({len(excluded)} of {len(species_cols)}):")
    # for s in excluded:
    #     print(f"  - {s}")
    excluded = []

    remaining = [s for s in species_cols if s not in excluded]

    pred_cols = [f"{s}{suffix}" for s in remaining if f"{s}{suffix}" in df.columns]
    true_cols = [s for s in remaining if f"{s}{suffix}" in df.columns]

    y_true = df[true_cols].astype(int).values
    y_pred = df[pred_cols].astype(int).values

    return {
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# def delta_precision(df: pd.DataFrame, species_cols: list) -> pd.DataFrame:
#     """For each species, compute precision_filtered - precision_pred.
#     Species with a missing/NaN filtered column are reported as NaN and
#     excluded from the average."""
#     rows = []
#     for species in species_cols:
#         pred_col = f"{species}{PRED_SUFFIX}"
#         filt_col = f"{species}{FILTERED_SUFFIX}"

#         if pred_col not in df.columns or filt_col not in df.columns:
#             rows.append({"species": species, "precision_pred": None,
#                          "precision_filtered": None, "delta_precision": None})
#             continue

#         y_true = df[species].astype(int)

#         if df[filt_col].isna().any():
#             precision_pred = precision_score(y_true, df[pred_col].astype(int), zero_division=0)
#             rows.append({"species": species, "precision_pred": precision_pred,
#                          "precision_filtered": None, "delta_precision": None})
#             continue

#         precision_pred = precision_score(y_true, df[pred_col].astype(int), zero_division=0)
#         precision_filtered = precision_score(y_true, df[filt_col].astype(int), zero_division=0)

#         rows.append({
#             "species": species,
#             "precision_pred": precision_pred,
#             "precision_filtered": precision_filtered,
#             "delta_precision": precision_filtered - precision_pred,
#         })

#     result = pd.DataFrame(rows)
#     valid = result["delta_precision"].dropna()
#     avg_delta = valid.mean()

#     print(f"\nAverage delta precision (filtered - raw) across "
#           f"{len(valid)} species with a defined value: {avg_delta:.3f}")

#     return result


# def delta_precision_excluding_zero(df: pd.DataFrame, species_cols: list) -> pd.DataFrame:
#     """Same as delta_precision(), but first excludes species whose
#     temporally-filtered precision/recall/F1 are all zero or undefined
#     (i.e. the filter wiped out every prediction for that species) using
#     the same exclusion logic as overall_scores(). This avoids a handful
#     of collapsed-to-zero species dominating the average delta."""

#     excluded = find_zero_or_undefined_species(df, species_cols, FILTERED_SUFFIX)
#     print(f"\nSpecies excluded from delta-precision average "
#           f"({len(excluded)} of {len(species_cols)}):")
#     for s in excluded:
#         print(f"  - {s}")

#     remaining = [s for s in species_cols if s not in excluded]

#     result = delta_precision(df, remaining)
#     valid = result["delta_precision"].dropna()

#     print(f"\nAverage delta precision (filtered - raw), excluding zero/undefined "
#           f"species, across {len(valid)} species: {valid.mean():.3f}")
#     print(f"Median delta precision (same subset): {valid.median():.3f}")

#     return result


def remove_incomplete_columns(df, selected_columns):
    """
    Remove the species that do not have corresponding _pred or _temporally_filtered columns. 
    """
    columns_to_remove = []
    valid_selected_columns = []

    for column in selected_columns:
        group = [
            column,
            f"{column}{PRED_SUFFIX}",
            f"{column}{FILTERED_SUFFIX}",
        ]

        missing = [col for col in group if col not in df.columns]

        if missing:
            print(f"Removing '{column}' group. Missing: {missing}")
            columns_to_remove.extend(
                col for col in group if col in df.columns
            )
        else:
            valid_selected_columns.append(column)

    cleaned_df = df.drop(columns=columns_to_remove)

    return cleaned_df, valid_selected_columns 


def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate_temporal_filtering.py your_file.csv") # /path/to/temporally_filtered_predictions.csv
        sys.exit(1)

    csv_path = sys.argv[1]
    df = pd.read_csv(csv_path)

    # Drop non orthoptera and hemiptera classes
    columns_to_drop = ["Silence", "Buzz", "Bird", "Silence_pred", "Buzz_pred", "Bird_pred"]
    df = df.drop(columns=columns_to_drop)
    print(df.shape)
    species_cols = get_species_columns(df)
    print(f"Detected {len(species_cols)} ground-truth species/label columns.")

    # Remove species where we do not have a prediction or temporally filtered prediction column
    df, valid_species = remove_incomplete_columns(
        df,
        species_cols
    )
    species_cols = valid_species
    print(df.shape)
    print("Valid species number: ", len(valid_species))    

    # Preserve all complete species before applying the support restriction.
    all_species = list(valid_species)
    print(df.shape)

    
    # TODO:
    # Maybe just use classification report here?
    # Then continue with calculating the precision deltas
    # Then do it for only species with > 50 samples

    # Per-species metrics
    results = evaluate(df, species_cols)

    # Get the delta precision
    results["precision_delta"] = results["precision_filtered"] - results["precision_pred"]

    # Filter the species based on their number of annotations
    mask_count = results["n_positive_true"] >= 50 # Can happen that there are species with 0 samples or the like now, as we discarded some samples without coordinates
    # mask_delta = results["precision_delta"] < 0.5 # Deltas with > 0.5 seem to be dropping completely...check them!
    # mask_delta = results["precision_delta"].abs() < 0.5 # Deltas with > 0.5 seem to be dropping completely...check them!
    # species_cols = results[mask_count & mask_delta]["species"].values # Update species cols
    species_cols = results[mask_count]["species"].values # Update species cols
    print(len(species_cols))
    # exit()

    # print("Species with high deltas:\n", results[~mask_delta])

    out_path = "temporally_filtered_species_metrics_per_class.csv"
    # results.to_csv(out_path, index=False)
    print(f"\nPer-species metrics saved to: {out_path}")
    results_print = results.copy()
    results_print["species"] = results["species"].str.replace(".", " ")
    print(results_print.to_string(index=False))

    # Do evaluation with classification report
    pred_columns = [f"{species}{PRED_SUFFIX}" for species in species_cols]
    filt_columns = [f"{species}{FILTERED_SUFFIX}" for species in species_cols]


    # Report all complete species, including species with zero support or scores.
    print(f"\n=== All species with complete columns (n={len(all_species)}) ===")
    for label, suffix in (
        ("Raw predictions", PRED_SUFFIX),
        ("Spatially filtered predictions", FILTERED_SUFFIX),
    ):
        print(f"\n--- {label} ---")
        for metric, value in overall_scores(df, all_species, suffix).items():
            print(f"{metric}: {value:.3f}")
    print("\nMean delta precision (filtered - raw), all species:")
    print(f"{results['precision_delta'].mean():.3f}")

    # Keep the original restricted comparison as a separate result.
    print(f"\n=== Species with >=50 positive annotations (n={len(species_cols)}) ===")
    if len(species_cols) == 0:
        print("No species meet this support threshold; restricted metrics skipped.")
        return



    # Overall macro/weighted metrics for raw predictions
    print("\n=== Overall metrics: raw predictions (_pred) ===")
    for k, v in overall_scores(df, species_cols, PRED_SUFFIX).items():
        print(f"{k}: {v:.3f}")

    # Overall macro/weighted metrics for temporally filtered predictions
    print("\n=== Overall metrics: temporally filtered predictions (_temporally_filtered) ===")
    for k, v in overall_scores(df, species_cols, FILTERED_SUFFIX).items():
        print(f"{k}: {v:.3f}")

    print("\n=== Mean delta precision (filtered - raw), >=50 positives:")
    mean_delta_precision = results[mask_count]["precision_delta"].mean()
    print(f"{mean_delta_precision:.3f}")


    # exit()


    # # Delta precision (filtered - raw) per species
    # print("\n=== Delta precision (filtered - raw) per species ===")
    # delta_df = delta_precision(df, species_cols)
    # delta_out_path = "filtered_species_delta_precision.csv"
    # # delta_df.to_csv(delta_out_path, index=False)
    # print(f"Per-species delta precision saved to: {delta_out_path}")
    # print(delta_df.to_string(index=False))

    # # Delta precision, excluding species whose filtered scores collapsed to zero/undefined
    # print("\n=== Delta precision, excluding collapsed-to-zero / undefined species ===")
    # delta_df_excl = delta_precision_excluding_zero(df, species_cols)
    # delta_excl_out_path = "species_delta_precision_excl_zero.csv"
    # # delta_df_excl.to_csv(delta_excl_out_path, index=False)
    # print(f"Filtered per-species delta precision saved to: {delta_excl_out_path}")


if __name__ == "__main__":
    main()