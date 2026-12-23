import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, classification_report

path = "/path/to/EuroInsectNet/test_with_predictions_and_meta_with_coarse.csv"
df = pd.read_csv(path)

non_species_cols = [
    "filename", "recording_file_name", "country_code", "region", "commune",
    "latitude", "longitude", "recorder",
    "Silence", "Buzz", "Bird",
    "Anth", "Bio", "Geo", "combo"
]

true_cols = [
    c for c in df.columns
    if not c.endswith("_pred")
    and c not in non_species_cols
    and f"{c}_pred" in df.columns
]
pred_cols = [f"{c}_pred" for c in true_cols]

print(f"Found {len(true_cols)} matched species columns")

# Binarise the species predictions
SPECIES_THRESHOLD = 0.5
df[pred_cols] = (df[pred_cols] > SPECIES_THRESHOLD).astype(int)


def get_active_species(sub_df, min_true_positives=10):
    """Species that clear the minimum true-sample threshold within sub_df."""
    return [c for c in true_cols if sub_df[c].sum() >= min_true_positives]


def compute_metrics(sub_df, min_true_positives=10):
    active_species = get_active_species(sub_df, min_true_positives)
    active_pred_cols = [f"{c}_pred" for c in active_species]

    if len(active_species) == 0:
        return pd.Series({
            "n_samples": len(sub_df), "n_active_species": 0,
            "precision_weighted": np.nan, "recall_weighted": np.nan, "f1_weighted": np.nan,
            "precision_macro": np.nan, "recall_macro": np.nan, "f1_macro": np.nan,
            "subset_accuracy": np.nan
        })

    y_true = sub_df[active_species].values
    y_pred = sub_df[active_pred_cols].values

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    subset_acc = accuracy_score(y_true, y_pred)

    return pd.Series({
        "n_samples": len(sub_df),
        "n_active_species": len(active_species),
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "subset_accuracy": subset_acc
    })


def per_species_report(sub_df, min_true_positives=10, sort_by="f1-score"):
    """
    Returns a per-species precision/recall/F1/support dataframe for species that occur min_true positives in sub_df.
    """
    active_species = get_active_species(sub_df, min_true_positives)
    active_pred_cols = [f"{c}_pred" for c in active_species]

    if len(active_species) == 0:
        print("No active species in this group.")
        return pd.DataFrame()

    y_true = sub_df[active_species].values
    y_pred = sub_df[active_pred_cols].values

    report_dict = classification_report(
        y_true, y_pred,
        target_names=active_species,
        output_dict=True,
        zero_division=0
    )

    # Drop the aggregate rows (micro/macro/weighted avg, accuracy) and keep only per-species
    aggregate_keys = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}
    per_species = {
        k: v for k, v in report_dict.items() if k not in aggregate_keys
    }

    report_df = pd.DataFrame(per_species).T
    report_df.index.name = "species"
    report_df = report_df.sort_values(sort_by, ascending=True)

    return report_df


def print_overlap_with_clean(active_species_sets, clean_label="Neither"):
    """
    Diagnostic: for each non-clean condition, reports how many species are
    active (>= threshold) in that condition, how many are active in the
    clean baseline, and how many are active in BOTH (i.e. how many species
    the paired f1_drop comparison in compare_to_clean() is actually based
    on). Also lists species active in one group but not the other, since
    those are silently excluded from the paired comparison entirely.
    """
    clean_set = active_species_sets[clean_label]
    print(f"\n=== Species overlap with '{clean_label}' (threshold used for active species) ===\n")
    for name, species_set in active_species_sets.items():
        if name == clean_label:
            continue
        shared = species_set & clean_set
        only_in_group = species_set - clean_set
        only_in_clean = clean_set - species_set
        print(f"  {name}: n_active={len(species_set)}, "
              f"n_active_{clean_label}={len(clean_set)}, "
              f"shared (used in comparison)={len(shared)}")
        if only_in_group:
            print(f"    Active in '{name}' but NOT in '{clean_label}' "
                  f"({len(only_in_group)}, excluded from comparison): {sorted(only_in_group)}")
        if only_in_clean:
            print(f"    Active in '{clean_label}' but NOT in '{name}' "
                  f"({len(only_in_clean)}, excluded from comparison): {sorted(only_in_clean)}")
        if len(species_set) > 0:
            pct_covered = 100 * len(shared) / len(species_set)
            print(f"    -> comparison covers {pct_covered:.1f}% of '{name}'s active species")


# --- Define the 4 Anth/Geo groups (Bio ignored entirely) ---
groups = {
    "Anth": df[(df["Anth"] == 1) & (df["Geo"] == 0)],
    "Geo": df[(df["Anth"] == 0) & (df["Geo"] == 1)],
    "Anth+Geo": df[(df["Anth"] == 1) & (df["Geo"] == 1)],
    "Neither": df[(df["Anth"] == 0) & (df["Geo"] == 0)],
    "All": df,
}

results = {name: compute_metrics(sub) for name, sub in groups.items()}
results_df = pd.DataFrame(results).T
print("\nPerformance by group:")
print(results_df)
# results_df.to_csv("performance_by_anth_geo_group.csv")


#######
### Sanity check: how much do each condition's active species overlap
### with the clean ("Neither") baseline? The paired f1_drop comparison
### below only ever considers species active in BOTH groups (inner join),
### so this makes that coverage explicit rather than implicit.
#######

MIN_TRUE_POSITIVES = 10

active_species_sets = {
    name: set(get_active_species(sub, min_true_positives=MIN_TRUE_POSITIVES))
    for name, sub in groups.items()
    if name != "All"
}

print_overlap_with_clean(active_species_sets, clean_label="Neither")


#######
### Compare the species performance from the noisy clips with the cleaner clips
#######

r_clean = per_species_report(groups["Neither"], min_true_positives=MIN_TRUE_POSITIVES)
r_anth  = per_species_report(groups["Anth"], min_true_positives=MIN_TRUE_POSITIVES)
r_geo   = per_species_report(groups["Geo"], min_true_positives=MIN_TRUE_POSITIVES)
r_both  = per_species_report(groups["Anth+Geo"], min_true_positives=MIN_TRUE_POSITIVES)

def compare_to_clean(r_noisy, label):
    if r_noisy.empty:
        print(f"No species meet min_true_positives threshold for '{label}' — skipping.")
        return pd.DataFrame()

    comp = r_clean[["f1-score", "support"]].join(
        r_noisy[["f1-score", "support"]],
        lsuffix="_clean", rsuffix=f"_{label}",
        how="inner"  # only species meeting min_true_positives in both groups
    )
    # comp = comp[comp[f"support_{label}"] >= 10]
    comp["f1_drop"] = comp["f1-score_clean"] - comp[f"f1-score_{label}"]
    return comp.sort_values("f1_drop", ascending=False)

comp_anth = compare_to_clean(r_anth, "anth")
comp_geo = compare_to_clean(r_geo, "geo")
comp_both = compare_to_clean(r_both, "both")

print("Anth vs Neither:\n", comp_anth)
print("\nGeo vs Neither:\n", comp_geo)
print("\nAnth+Geo vs Neither:\n", comp_both)


# Aggregate summary
def summarize_f1_drop(comp, label):
    if comp.empty:
        return pd.Series({
            "n_species_compared": 0,
            "mean_f1_drop": np.nan,
            "median_f1_drop": np.nan,
            "std_f1_drop": np.nan,
            "n_improved": np.nan,
            "n_worsened": np.nan,
            "n_unchanged": np.nan,
            "pct_worsened": np.nan,
            "max_f1_drop": np.nan,
            "min_f1_drop": np.nan,
        })

    drops = comp["f1_drop"]

    return pd.Series({
        "n_species_compared": len(drops),
        "mean_f1_drop": drops.mean(),
        "median_f1_drop": drops.median(),
        "std_f1_drop": drops.std(),
        "n_improved": (drops < 0).sum(),      # negative drop = f1 went up under noise
        "n_worsened": (drops > 0).sum(),      # positive drop = f1 went down under noise
        "n_unchanged": (drops == 0).sum(),
        "pct_worsened": (drops > 0).mean() * 100,
        "max_f1_drop": drops.max(),           # single worst-hit species
        "min_f1_drop": drops.min(),           # single most-improved species
    })

summary_anth = summarize_f1_drop(comp_anth, "anth")
summary_geo = summarize_f1_drop(comp_geo, "geo")
summary_both = summarize_f1_drop(comp_both, "both")

summary_df = pd.DataFrame({
    "Anth": summary_anth,
    "Geo": summary_geo,
    "Anth+Geo": summary_both,
}).T

print("\nAggregate F1 drop summary by noise condition:")
print(summary_df)



from scipy.stats import binomtest, wilcoxon

def statistical_tests(comp, label):
    if comp.empty or len(comp) < 2:
        return pd.Series({
            "binom_pvalue": np.nan,
            "wilcoxon_pvalue": np.nan,
            "wilcoxon_statistic": np.nan,
        })

    drops = comp["f1_drop"]
    n = len(drops)
    n_worsened = (drops > 0).sum()

    # Binomial test: is n_worsened significantly different from 50% of n?
    binom_result = binomtest(n_worsened, n, p=0.5, alternative="two-sided")

    # Wilcoxon signed-rank test: paired test on f1_drop values themselves
    # (drops that are exactly 0 are automatically excluded by scipy)
    try:
        wilcoxon_stat, wilcoxon_p = wilcoxon(drops)
    except ValueError:
        # happens if all drops are 0, or too few non-zero pairs
        wilcoxon_stat, wilcoxon_p = np.nan, np.nan

    return pd.Series({
        "binom_pvalue": binom_result.pvalue,
        "wilcoxon_pvalue": wilcoxon_p,
        "wilcoxon_statistic": wilcoxon_stat,
    })

stats_anth = statistical_tests(comp_anth, "anth")
stats_geo = statistical_tests(comp_geo, "geo")
stats_both = statistical_tests(comp_both, "both")

stats_df = pd.DataFrame({
    "Anth": stats_anth,
    "Geo": stats_geo,
    "Anth+Geo": stats_both,
}).T
print(stats_df)

# Merge into the existing summary table
summary_df = summary_df.join(stats_df)

# print("\nAggregate F1 drop summary by noise condition (with significance tests):")
# print(summary_df)

# summary_df.to_csv("f1_drop_summary_by_condition.csv")


def format_summary_for_paper(summary_df, decimals=3):
    """
    Reshapes summary_df into the exact table layout used in the paper
    (Condition | Species | Mean dF1 | Median dF1 | SD | % Worsened | Range),
    dropping the significance-test columns (binom/wilcoxon), which are
    reported in prose rather than in this table. Rows with 0 compared
    species (e.g. Anth+Geo) are kept but shown with dashes.
    """
    rows = []
    for condition, row in summary_df.iterrows():
        n = row["n_species_compared"]
        if pd.isna(n) or n == 0:
            rows.append({
                "Condition": condition, "Species": 0,
                "Mean dF1": "--", "Median dF1": "--", "SD": "--",
                "% Worsened": "--", "Range": "--",
            })
            continue
        rows.append({
            "Condition": condition,
            "Species": int(n),
            "Mean dF1": round(row["mean_f1_drop"], decimals),
            "Median dF1": round(row["median_f1_drop"], decimals),
            "SD": round(row["std_f1_drop"], decimals),
            "% Worsened": round(row["pct_worsened"], 1),
            "Range": f"[{row['min_f1_drop']:.{decimals}f}, {row['max_f1_drop']:.{decimals}f}]",
        })
    return pd.DataFrame(rows).set_index("Condition")


print("\nPaper-formatted F1 drop summary (Wilcoxon/binomial reported separately in prose):")
paper_summary_df = format_summary_for_paper(summary_df)
print(paper_summary_df)
# paper_summary_df.to_csv("f1_drop_summary_for_paper.csv")

print("\nSignificance tests (for prose, not included in the summary table above):")
print(stats_df)