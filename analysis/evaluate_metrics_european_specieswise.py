import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, classification_report, multilabel_confusion_matrix
from scipy.stats import spearmanr, pearsonr

if __name__=='__main__':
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

    # Number of positive samples per species
    species_support = y_true.sum(axis=0)

    # Only evaluate species with >= 50 positives
    min_support = 50
    valid_species_idx = np.where(species_support >= min_support)[0]
    print(f"\nSpecies with at least {min_support} positives: {len(valid_species_idx)}")

    # Compute confusion matrices for all species
    mcm = multilabel_confusion_matrix(y_true, y_pred_bin)

    fp_fn_stats = []
    for idx in valid_species_idx:
        species_name = target_names[idx]

        tn, fp, fn, tp = mcm[idx].ravel()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        fp_fn_stats.append({
            "species": species_name,
            "support": int(species_support[idx]),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "FDR": fp / (fp + tp) if (fp + tp) > 0 else 0, # false discovery rate (how often is the model wrong, when it predicts a certain class?)
            "FNR": fn / (fn + tp) if (fn + tp) > 0 else 0,
        })

    df_fp_fn = pd.DataFrame(fp_fn_stats)

    # Sort by the false negative rate
    df_fp_fn_fn_sorted = df_fp_fn.sort_values(by="FNR", ascending=False)

    # Sort by the false discovery rate
    df_fp_fn_fp_sorted = df_fp_fn.sort_values(by="FDR", ascending=False)

    print("\nSpecies with most false negatives:")
    print(df_fp_fn_fn_sorted[[
        "species", "support", "TP", "FP", "FN",
        "precision", "recall", "f1", "FDR", "FNR"
    ]].head(20))

    print("\nSpecies with most false positives:")
    print(df_fp_fn_fp_sorted[[
        "species", "support", "TP", "FP", "FN",
        "precision", "recall", "f1", "FDR", "FNR"
    ]].head(20))

    # Save to CSV
    df_fp_fn.to_csv(
        os.path.join(path, "./species_fp_fn_analysis.csv"),
        index=False
    )
    # exit()


    print("\n\nWhole test set:")
    print("F1 macro: ", f1_score(y_true, y_pred_bin, average="macro", zero_division=0))
    print("F1 weighted: ", f1_score(y_true, y_pred_bin, average="weighted", zero_division=0))

    # Generate classification report
    print()
    clf_report = classification_report(y_true, y_pred_bin, target_names=target_names, zero_division=0, digits=3)
    print(clf_report)
    clf_report_dict = classification_report(y_true, y_pred_bin, target_names=target_names, zero_division=0, digits=3, output_dict=True)
    df_report = pd.DataFrame(clf_report_dict).T

    # Get the averages to append them in the end later
    avg_rows = ["micro avg", "macro avg", "weighted avg", "samples avg"]
    df_avg = df_report.loc[df_report.index.intersection(avg_rows)]
    
    # Only use the species
    df_classes = df_report.drop(index=avg_rows, errors="ignore")
    df_classes_sorted = df_classes.sort_values(by="f1-score", ascending=False)

    # Append the averages at the end
    df_final = pd.concat([df_classes_sorted, df_avg])
    df_final = df_final.round(3)
    df_final.index.name = "species"
    df_final = df_final.reset_index()
    print(df_final)

    # =======
    # Check for correlation between species F1-score and training annotations
    # =======

    if not os.path.exists("./analysis/species_training_counts.csv"):
        print("There is no species count file. Abort...")
        exit()
    
    # Load total positive-sample counts per species
    df_counts = pd.read_csv("./analysis/species_training_counts.csv")
    df_counts = df_counts.rename(columns={
        "count": "n_positive_samples"
    })

    # df_classes contains one row per species from the classification report.
    # Preserve the species names currently stored in its index.
    df_species_f1 = (
        df_classes
        .reset_index()
        .rename(columns={
            "index": "species",
            "f1-score": "f1"
        })
    )

    # Merge training/overall counts with evaluation F1 scores
    df_f1_counts = df_species_f1.merge(
        df_counts[["species", "n_positive_samples"]],
        on="species",
        how="inner",
        validate="one_to_one"
    )
    print(df_f1_counts.shape)

    # Remove rows with missing or invalid values
    df_f1_counts = df_f1_counts.dropna(
        subset=["f1", "n_positive_samples"]
    )
    print(df_f1_counts.shape)
    print(df_f1_counts.head())

    # Spearman rank correlation
    corr, p_value = spearmanr(
        df_f1_counts["n_positive_samples"],
        df_f1_counts["f1"]
    )
    print(f"Number of matched species: {len(df_f1_counts)}")
    print(f"Spearman correlation: {corr:.4f}")
    print(f"p-value: {p_value:.4g}")

    # Pearson correlation
    corr, p_value = pearsonr(
        df_f1_counts["n_positive_samples"],
        df_f1_counts["f1"]
    )
    print(f"Number of matched species: {len(df_f1_counts)}")
    print(f"Pearson correlation: {corr:.4f}")
    print(f"p-value: {p_value:.4g}")

    # Pearson correlation on log transformed counts
    corr, p_value = pearsonr(
        np.log10(df_f1_counts["n_positive_samples"].values),
        df_f1_counts["f1"].values
    )
    print("\nLog-transformed counts: ")
    print(f"Number of matched species: {len(df_f1_counts)}")
    print(f"Pearson correlation: {corr:.4f}")
    print(f"p-value: {p_value:.4g}")

    # Plot the training counts vs f1 scores
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 5))

    sns.regplot(
        data=df_f1_counts,
        x="n_positive_samples",
        y="f1",
        # logx=True, 
        scatter_kws={"s": 60, "alpha": 0.8},
        line_kws={"color": "red"}
    )
    plt.xscale("log")
    plt.xlabel("Number of training annotations (log scale)")
    plt.ylabel("Species F1 score")
    # plt.title("Relationship between species counts and F1 score")

    plt.tight_layout()
    plt.show()
    plt.savefig("./analysis/correlation_training_counts_f1.pdf", dpi=300, bbox_inches="tight")

    # df_final.to_csv(f"european_insectnet_metrics_{threshold}.csv", index=False)


    # mlcm = multilabel_confusion_matrix(y_true, y_pred_bin)

    # # False positives: predicted 1 but actually 0
    # false_positives = (y_pred_bin == 1) & (y_true == 0)
    # true_positives = (y_pred_bin == 1) & (y_true == 1)

    # # Initialize co-occurrence matrix
    # co_confusion = np.zeros((len(target_names), len(target_names)), dtype=int)

    # # Count co-occurrence of false positives and the actual class
    # for i in range(len(y_true)):
    #     for pred_class in np.where(false_positives[i])[0]:
    #         for true_class in np.where(y_true[i])[0]:
    #             co_confusion[true_class, pred_class] += 1

    # # Convert to DataFrame with labels
    # co_df = pd.DataFrame(co_confusion, index=target_names, columns=target_names)
    # # co_df.to_csv(f'analysis/co-confusion_{partition}.csv')

    # print(co_df)

    # Plotting
    # plt.figure(figsize=(14, 12))
    # sns.heatmap(co_df, annot=True, fmt="d", cmap="viridis", linewidths=0.5)
    # plt.title("Label Misclassification Co-occurrence Matrix\n(True Class → Predicted as)", fontsize=14)
    # plt.xlabel("Predicted (False Positive) Label")
    # plt.ylabel("True Label")
    # plt.xticks(rotation=90)
    # plt.yticks(rotation=0)
    # plt.tight_layout()
    # plt.savefig(f'analysis/cnn10-test-ccm.png')