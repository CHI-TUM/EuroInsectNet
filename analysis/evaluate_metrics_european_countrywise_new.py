import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, classification_report, multilabel_confusion_matrix
from scipy.stats import spearmanr, wilcoxon


def get_group_results(df_eval, group_col, y_true, y_pred_bin, min_group_samples,
                       min_species_samples, target_names):
    """
    Per-group analysis where the 'valid species' mask is computed
    SEPARATELY within each group (original approach).
    Kept for comparison against the shared-species version below.
    """
    valid_groups = (
        df_eval[group_col]
        .value_counts()
    )
    valid_groups = [
        g for g in valid_groups[valid_groups >= min_group_samples].index
        if g != "Unknown"
    ]

    results = []
    for group in valid_groups:
        idx = df_eval[group_col] == group
        y_t = y_true[idx]
        y_p = y_pred_bin[idx]

        species_support = y_t.sum(axis=0)
        valid_species = species_support >= min_species_samples

        macro_f1 = f1_score(y_t, y_p, average="macro", zero_division=0)
        macro_f1_filtered = f1_score(
            y_t[:, valid_species], y_p[:, valid_species],
            average="macro", zero_division=0
        )
        weighted_f1 = f1_score(y_t, y_p, average="weighted", zero_division=0)
        weighted_f1_filtered = f1_score(
            y_t[:, valid_species], y_p[:, valid_species],
            average="weighted", zero_division=0
        )

        results.append({
            group_col: group,
            "n_samples": int(idx.sum()),
            "n_species_included": int(valid_species.sum()),
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_f1_filtered": macro_f1_filtered,
            "weighted_f1_filtered": weighted_f1_filtered,
        })

    return pd.DataFrame(results), valid_groups


def get_shared_species_mask(df_eval, group_col, valid_groups, y_true,
                             min_species_samples, target_names, label):
    """
    Computes ONE species mask shared across all groups: a species is kept
    only if it has >= min_species_samples true positives in EVERY valid
    group (intersection filtering). This makes group comparisons apples-
    to-apples (same species set evaluated everywhere) rather than each
    group being scored on whichever species happened to be common there.

    Prints a sanity check: per-group species counts before intersection,
    and which species survive / get dropped.
    """
    print(f"\n--- Sanity check: species support per {group_col} (threshold={min_species_samples}) ---")

    per_group_valid = {}
    for group in valid_groups:
        idx = df_eval[group_col] == group
        y_t = y_true[idx]
        species_support = y_t.sum(axis=0)
        valid_species = species_support >= min_species_samples
        per_group_valid[group] = valid_species
        n_valid = int(valid_species.sum())
        print(f"  {label} '{group}': n_samples={int(idx.sum())}, "
              f"species with >= {min_species_samples} samples = {n_valid} / {len(target_names)}")

    # Intersection across all groups: species must clear the threshold everywhere
    shared_mask = np.ones(len(target_names), dtype=bool)
    for valid_species in per_group_valid.values():
        shared_mask &= valid_species

    shared_species_names = [t for t, keep in zip(target_names, shared_mask) if keep]
    dropped_species_names = [t for t, keep in zip(target_names, shared_mask) if not keep]

    print(f"\n  Shared species set (present with >= {min_species_samples} samples "
          f"in ALL {len(valid_groups)} {label} groups): {len(shared_species_names)} / {len(target_names)}")
    print(f"  Kept:    {shared_species_names}")
    print(f"  Dropped: {dropped_species_names}")

    if len(shared_species_names) == 0:
        print(f"  WARNING: intersection is EMPTY. No species clears the threshold in every "
              f"{label} group -> shared-species F1 cannot be computed as-is. "
              f"Consider lowering min_species_samples, reducing min_group_samples, "
              f"or using a global (non-intersection) threshold instead.")
    elif len(shared_species_names) < 5:
        print(f"  WARNING: only {len(shared_species_names)} species survive the intersection. "
              f"Macro F1 over this few species may be noisy/unrepresentative — interpret with caution.")

    return shared_mask, shared_species_names, per_group_valid


def analyze_species_overlap(per_group_valid, target_names, label, min_subset_size=2, top_n=5):
    """
    Diagnostic for when the full-intersection species set is empty/too small.

    Prints:
      1) A pairwise overlap matrix: for every pair of groups, how many
         species clear the threshold in BOTH.
      2) For every possible subset size (from all groups down to
         min_subset_size), the best-scoring subsets of groups by number of
         shared species (intersection across just that subset) — so you can
         see e.g. "these 3 countries alone share 11 species" and choose to
         restrict the comparison to that subset instead of all 6 groups.
    """
    import itertools

    groups = list(per_group_valid.keys())

    print(f"\n--- Pairwise species overlap between {label} groups "
          f"(species meeting the threshold in BOTH groups of the pair) ---")
    overlap_matrix = pd.DataFrame(index=groups, columns=groups, dtype=int)
    for g1, g2 in itertools.product(groups, groups):
        overlap_matrix.loc[g1, g2] = int((per_group_valid[g1] & per_group_valid[g2]).sum())
    print(overlap_matrix)

    print(f"\n--- Best {label} subsets by shared species count (intersection within the subset) ---")
    best_overall = (None, -1, [])
    for k in range(len(groups), min_subset_size - 1, -1):
        combo_scores = []
        for combo in itertools.combinations(groups, k):
            mask = np.ones(len(target_names), dtype=bool)
            for g in combo:
                mask &= per_group_valid[g]
            combo_scores.append((combo, int(mask.sum()), mask))
        combo_scores.sort(key=lambda x: x[1], reverse=True)

        print(f"  Subset size {k}:")
        for combo, n_shared, _ in combo_scores[:top_n]:
            print(f"    {combo}: {n_shared} shared species")

        if combo_scores and combo_scores[0][1] > best_overall[1]:
            best_combo, best_n, best_mask = combo_scores[0]
            best_overall = (best_combo, best_n, [t for t, keep in zip(target_names, best_mask) if keep])

    if best_overall[0] is not None and best_overall[1] > 0:
        print(f"\n  Highest-scoring subset found: {best_overall[0]} with {best_overall[1]} shared species")
        print(f"  Species: {best_overall[2]}")

    return overlap_matrix


def get_shared_species_results(df_eval, group_col, valid_groups, y_true, y_pred_bin,
                                shared_mask):
    """
    Recomputes F1 for every group using the SAME fixed species mask
    (shared_mask), so differences across groups reflect the group only,
    not a shifting set of species being averaged over.
    """
    results = []
    for group in valid_groups:
        idx = df_eval[group_col] == group
        y_t = y_true[idx]
        y_p = y_pred_bin[idx]

        macro_f1_shared = f1_score(
            y_t[:, shared_mask], y_p[:, shared_mask],
            average="macro", zero_division=0
        )
        weighted_f1_shared = f1_score(
            y_t[:, shared_mask], y_p[:, shared_mask],
            average="weighted", zero_division=0
        )

        results.append({
            group_col: group,
            "n_samples": int(idx.sum()),
            "macro_f1_shared_species": macro_f1_shared,
            "weighted_f1_shared_species": weighted_f1_shared,
        })

    return pd.DataFrame(results)


def paired_group_comparison(df_eval, group_col, group_a, group_b, y_true, y_pred_bin,
                             per_group_valid, target_names, label):
    """
    Controlled, paired comparison between exactly two groups: restricts to
    the species that clear the threshold in BOTH group_a and group_b, computes
    a per-species F1 score within each group, and runs a Wilcoxon signed-rank
    test on the paired per-species differences.

    This is the statistically defensible version of "is the model better in
    group_a than group_b" when the two groups don't have identical species
    composition: instead of comparing two macro-F1 numbers computed over two
    different species sets, it compares the SAME species, one F1 pair per
    species, and tests whether the paired differences are systematically
    non-zero.

    Returns a per-species F1 DataFrame, plus (statistic, p-value) from the
    Wilcoxon test (None, None) if there are too few species to test.
    """
    print(f"\n=== Paired {label} comparison: {group_a} vs {group_b} ===\n")

    shared_mask = per_group_valid[group_a] & per_group_valid[group_b]
    shared_species = [t for t, keep in zip(target_names, shared_mask) if keep]
    n_shared = len(shared_species)

    print(f"  Species meeting the threshold in BOTH {group_a} and {group_b}: {n_shared}")
    if n_shared == 0:
        print("  No shared species -> cannot run a paired comparison.")
        return None, (None, None)

    idx_a = df_eval[group_col] == group_a
    idx_b = df_eval[group_col] == group_b

    y_t_a, y_p_a = y_true[idx_a][:, shared_mask], y_pred_bin[idx_a][:, shared_mask]
    y_t_b, y_p_b = y_true[idx_b][:, shared_mask], y_pred_bin[idx_b][:, shared_mask]

    # Per-species (per-column) F1, computed separately within each group
    f1_a = [f1_score(y_t_a[:, i], y_p_a[:, i], zero_division=0) for i in range(n_shared)]
    f1_b = [f1_score(y_t_b[:, i], y_p_b[:, i], zero_division=0) for i in range(n_shared)]

    # Number of TRUE test-set samples of each species, within each group
    # (i.e. species support: how many test examples of that species this
    # group actually has — not the predicted count).
    n_a = y_t_a.sum(axis=0)
    n_b = y_t_b.sum(axis=0)

    df_paired = pd.DataFrame({
        "species": shared_species,
        f"n_{group_a}": n_a,
        f"n_{group_b}": n_b,
        f"f1_{group_a}": f1_a,
        f"f1_{group_b}": f1_b,
    })
    df_paired["diff"] = df_paired[f"f1_{group_a}"] - df_paired[f"f1_{group_b}"]

    print(df_paired.sort_values(by="diff", ascending=False).to_string(index=False))
    print(f"\n  Mean F1 ({group_a}): {np.mean(f1_a):.4f}   Mean F1 ({group_b}): {np.mean(f1_b):.4f}")
    print(f"  Mean paired difference ({group_a} - {group_b}): {np.mean(df_paired['diff']):.4f}")

    # Wilcoxon needs a reasonable number of non-zero-difference pairs to be meaningful
    n_nonzero = int((df_paired["diff"] != 0).sum())
    if n_shared < 6 or n_nonzero < 6:
        print(f"  NOTE: only {n_shared} shared species ({n_nonzero} with nonzero difference) — "
              f"too few for a reliable Wilcoxon signed-rank test. Treat this as descriptive only.")
        stat, p = None, None
    else:
        stat, p = wilcoxon(df_paired[f"f1_{group_a}"], df_paired[f"f1_{group_b}"])
        print(f"  Wilcoxon signed-rank test: statistic={stat:.4f}, p-value={p:.4f}")

    return df_paired, (stat, p)


if __name__ == '__main__':
    # 48kHz
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS/training/InsectSetDSBalanced-48k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_None_1" # CNN10
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS/training/InsectSetDSBalanced-48k_Cnn14-32k-T_Adam_0.001_32_epoch_30_None_None_1" # CNN14
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS/training/InsectSetDSBalanced-48k_EfficientNet-B7-T_Adam_0.001_32_epoch_30_None_None_1" # EfficientNetB7
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS/training/InsectSetDSBalanced-48k_ResNet-50-T_Adam_0.0001_32_epoch_30_None_None_1" # ResNet50

    # different models
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS_withVal/training/InsectSetDSBalanced-96k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_None_1" # Cnn10
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS_withVal/training/InsectSetDSBalanced-96k_Cnn14-32k-T_Adam_0.001_32_epoch_30_None_None_1" # Cnn14
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS_withVal/training/InsectSetDSBalanced-96k_EfficientNet-B7-T_Adam_0.001_32_epoch_30_None_None_1" # EfficientNetB7
    # path = "/path/to/insect_paper_europe/results/different_models/cnns_ECOSS_withVal/training/InsectSetDSBalanced-96k_ResNet-50-T_Adam_0.0001_32_epoch_30_None_None_1" # ResNet50
    # path = "/path/to/insect_paper_europe/results/different_models/ast_ECOSS_withVal/training/InsectSetDSBalanced-ast_ASTModel-T_AdamW_1e-05_16_epoch_30_None_None_1" # AST
    # path = "/path/to/insect_paper_europe/results/different_models/passt_ECOSS_withVal/training/InsectSetDSBalanced-passt_PaSST-FullFT_Adam_1e-05_16_epoch_30_None_None_1" # PaSST
    # path = "/path/to/insect_paper_europe/results/different_models/ssast_ECOSS_withVal/training/InsectSetDSBalanced-ssast_SSASTModel-T_Adam_0.0001_16_epoch_30_None_None_1" # SSAST
    # path = "/path/to/insect_paper_europe/results/different_models/clap_ECOSS_withVal/training/InsectSetDSBalanced-48k-clap_CLAP-FullFT_Adam_1e-05_16_epoch_30_None_None_1" # CLAP
    # path = "/path/to/insect_paper_europe/results/different_models/aves_ECOSS_withVal/training/InsectSetDSBalanced-aves_AVES-FullFT-T_Adam_1e-05_16_epoch_30_None_None_1" # AVES

    # top 3
    path = "/path/to/insect_paper_europe/results/top3/cnn10/training/InsectSetDSBalanced-96k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_None_1" # CNN10
    # path = "/path/to/insect_paper_europe/results/top3/cnn10/training/InsectSetDSBalanced-96k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_AddSpectrogramNoise_1"
    # path = "/path/to/insect_paper_europe/results/top3/resnet/training/InsectSetDSBalanced-96k_ResNet-50-T_Adam_0.0001_32_epoch_30_None_None_1" # ResNet50
    y_pred_probs = pd.read_csv(os.path.join(path, "_test/test_results.csv")).iloc[:, 2:]  # shape (6161, 30)
    y_true = np.load(os.path.join(path, "_test/test_targets.npy"))  # shape (6161, 30)
    df_test_with_meta = pd.read_csv("./test_with_location_metadata.csv")
    check_all = False

    if not check_all:
        if "Bird" in y_pred_probs.columns:
            y_pred_probs = y_pred_probs.drop(columns=["Bird"])
            y_true = y_true[:, :-1]
        if "Buzz" in y_pred_probs.columns:
            y_pred_probs = y_pred_probs.drop(columns=["Buzz"])
            y_true = y_true[:, :-1]
        if "Silence" in y_pred_probs.columns:
            y_pred_probs = y_pred_probs.drop(columns=["Silence"])
            y_true = y_true[:, :-1]

    print(y_true[:5, :])

    df_test = pd.read_csv("/path/to/insect_paper/test.csv")
    df_test_sub = df_test.iloc[:, 1:-3]
    y_from_df = df_test_sub.to_numpy(dtype=int)
    print(y_pred_probs.shape)

    target_names = y_pred_probs.columns.tolist()
    # print("Target names: ", target_names)
    y_pred_probs = y_pred_probs.values
    print("Preds shape: ", y_pred_probs.shape)
    # Apply threshold to get predicted labels (binary)
    threshold = 0.5
    y_pred_bin = (y_pred_probs > threshold).astype(int)
    print(y_true.shape)

    # Minimum true-sample count for a species to be "included" in an F1 average.
    # Used both for the original per-group filtering and the new shared-species filtering.
    MIN_SPECIES_SAMPLES = 10

    # =========================================================================
    # COUNTRY ANALYSIS
    # =========================================================================
    print("\n\n=== Country analysis (original: species mask computed per-group) ===\n\n")
    df_eval = df_test_with_meta.copy()
    min_country_samples = 50

    df_country_results, valid_countries = get_group_results(
        df_eval, "country_code", y_true, y_pred_bin,
        min_group_samples=min_country_samples,
        min_species_samples=MIN_SPECIES_SAMPLES,
        target_names=target_names,
    )

    print(df_country_results.sort_values(by="n_samples", ascending=False))

    corr, p = spearmanr(df_country_results["n_samples"], df_country_results["macro_f1_filtered"])
    print("Spearman correlation (per-group-filtered):", corr)
    print("p-value:", p)

    print("\n\n=== Country analysis (NEW: shared species set across all countries) ===\n\n")
    shared_mask_country, shared_species_country, per_group_valid_country = get_shared_species_mask(
        df_eval, "country_code", valid_countries, y_true,
        min_species_samples=MIN_SPECIES_SAMPLES, target_names=target_names, label="country",
    )

    # If the full intersection is empty/thin, look at pairwise overlap and
    # the best-scoring SUBSET of groups instead of forcing all groups together.
    analyze_species_overlap(per_group_valid_country, target_names, label="country")

    # Controlled paired comparison for the best-overlapping pair (FR vs DE)
    if "FR" in per_group_valid_country and "DE" in per_group_valid_country:
        df_paired_fr_de, (stat_fr_de, p_fr_de) = paired_group_comparison(
            df_eval, "country_code", "FR", "DE", y_true, y_pred_bin,
            per_group_valid_country, target_names, label="country"
        )

    if len(shared_species_country) > 0:
        df_country_shared = get_shared_species_results(
            df_eval, "country_code", valid_countries, y_true, y_pred_bin, shared_mask_country
        )
        # Merge with original results for a side-by-side comparison
        df_country_compare = df_country_results.merge(df_country_shared, on=["country_code", "n_samples"])
        print(df_country_compare.sort_values(by="n_samples", ascending=False)[
            ["country_code", "n_samples", "n_species_included",
             "macro_f1_filtered", "macro_f1_shared_species",
             "weighted_f1_filtered", "weighted_f1_shared_species"]
        ])

        corr_shared, p_shared = spearmanr(df_country_shared["n_samples"], df_country_shared["macro_f1_shared_species"])
        print("\nSpearman correlation (shared-species):", corr_shared)
        print("p-value:", p_shared)

    # =========================================================================
    # RECORDER ANALYSIS
    # =========================================================================
    print("\n\n=== Recorder analysis (original: species mask computed per-group) ===\n\n")
    df_eval = df_test_with_meta.copy()
    min_recorder_samples = 50

    df_recorder_results, valid_recorders = get_group_results(
        df_eval, "recorder", y_true, y_pred_bin,
        min_group_samples=min_recorder_samples,
        min_species_samples=MIN_SPECIES_SAMPLES,
        target_names=target_names,
    )

    print(df_recorder_results.sort_values(by="n_samples", ascending=False))

    corr, p = spearmanr(df_recorder_results["n_samples"], df_recorder_results["macro_f1_filtered"])
    print("Spearman correlation (per-group-filtered):", corr)
    print("p-value:", p)

    print("\n\n=== Recorder analysis (NEW: shared species set across all recorders) ===\n\n")
    shared_mask_recorder, shared_species_recorder, per_group_valid_recorder = get_shared_species_mask(
        df_eval, "recorder", valid_recorders, y_true,
        min_species_samples=MIN_SPECIES_SAMPLES, target_names=target_names, label="recorder",
    )

    analyze_species_overlap(per_group_valid_recorder, target_names, label="recorder")

    # Controlled paired comparison for the best-overlapping pair (AudioMoth vs ZoomH4n)
    if "AudioMoth" in per_group_valid_recorder and "ZoomH4n" in per_group_valid_recorder:
        df_paired_am_zh, (stat_am_zh, p_am_zh) = paired_group_comparison(
            df_eval, "recorder", "AudioMoth", "ZoomH4n", y_true, y_pred_bin,
            per_group_valid_recorder, target_names, label="recorder"
        )

    if len(shared_species_recorder) > 0:
        df_recorder_shared = get_shared_species_results(
            df_eval, "recorder", valid_recorders, y_true, y_pred_bin, shared_mask_recorder
        )
        df_recorder_compare = df_recorder_results.merge(df_recorder_shared, on=["recorder", "n_samples"])
        print(df_recorder_compare.sort_values(by="n_samples", ascending=False)[
            ["recorder", "n_samples", "n_species_included",
             "macro_f1_filtered", "macro_f1_shared_species",
             "weighted_f1_filtered", "weighted_f1_shared_species"]
        ])

        corr_shared, p_shared = spearmanr(df_recorder_shared["n_samples"], df_recorder_shared["macro_f1_shared_species"])
        print("\nSpearman correlation (shared-species):", corr_shared)
        print("p-value:", p_shared)


    # Consider not using Spearman correlation alone to check performance vs. group.
    # Rather do a direct group comparison (e.g. per-species-per-group F1 matrix +
    # mixed-effects model with species as random effect and group as fixed effect,
    # or a paired/repeated-measures test restricted to species present in >=2 groups).
    # This separates the "species effect" from the "group effect" more cleanly than
    # a single hard sample-count cutoff can.

    # import statsmodels.formula.api as smf
    # sample_correct = np.all(y_true == y_pred_bin, axis=1)
    # df_eval = df_test_with_meta.copy()
    # df_eval["correct"] = sample_correct.astype(int)
    # model = smf.logit("correct ~ C(recorder)", data=df_eval).fit()
    # print(model.summary())