import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, classification_report, multilabel_confusion_matrix

def bootstrap_f1_cis(y_true, y_pred_bin, target_names, n_bootstraps=1000, ci=95,
                      zero_division=0, seed=42, compute_per_class=True):
    """
    Bootstrap CI for macro F1 and weighted F1, computed from the exact same
    resampled rows each iteration so the macro CI stays consistent with any
    per-class CIs. Per-class CIs are optional (compute_per_class=False skips
    them and only returns macro/weighted CIs, which is faster and avoids
    storing per-class score lists when you don't need that breakdown).
 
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
            # one call gets per-class F1 for every label at once
            f1s = f1_score(yt, yp, average=None, zero_division=zero_division)
            for name, f1 in zip(target_names, f1s):
                per_class_scores[name].append(f1)
            macro_scores.append(np.mean(f1s))  # consistent with the per-class draws above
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
    # path = "/path/to/insect_paper_europe/results/final/cnn10/training/InsectSetDSBalanced-96k_Cnn10-32k-T_AdamW_0.001_32_epoch_30_None_None_1" # CNN10 final
    # path = "/path/to/insect_paper_europe/results/top3/cnn10/training/InsectSetDSBalanced-96k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_AddSpectrogramNoise_1"
    # path = "/path/to/insect_paper_europe/results/top3/resnet/training/InsectSetDSBalanced-96k_ResNet-50-T_Adam_0.0001_32_epoch_30_None_None_1" # ResNet50
    # y_pred_probs = pd.read_csv(os.path.join(path, "_test/test_results.csv")).iloc[:, 2:]  # shape (6161, 30)
    # y_true = np.load(os.path.join(path, "_test/test_targets.npy"))  # shape (6161, 30)

    # Evaluate the dev set performance
    y_pred_probs = pd.read_csv(os.path.join(path, "_best/dev_results.csv")).iloc[:, 2:]  # shape (6161, 30)
    y_true = np.load(os.path.join(path, "_best/dev_targets.npy"))  # shape (6161, 30)
    check_all = False

    compute_CIs = True
    compute_per_class_CIs = False
    n_bootstraps = 1000
    ci_level = 95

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

    # df_test = pd.read_csv("/path/to/insect_paper/test.csv")
    # df_test_sub = df_test.iloc[:, 1:-3]
    # y_from_df = df_test_sub.to_numpy(dtype=int)
    # print(y_pred_probs.shape)
       
    
    target_names = y_pred_probs.columns.tolist()
    # print("Target names: ", target_names)
    y_pred_probs = y_pred_probs.values
    print("Preds shape: ", y_pred_probs.shape)
    # Apply threshold to get predicted labels (binary)
    threshold = 0.5
    y_pred_bin = (y_pred_probs > threshold).astype(int)
    print(y_true.shape)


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
    # df_classes = df_classes[df_classes["support"] > 50]
    df_classes_sorted = df_classes.sort_values(by="f1-score", ascending=False)

    # Append the averages at the end
    df_final = pd.concat([df_classes_sorted, df_avg])
    df_final = df_final.round(3)
    df_final.index.name = "species"
    df_final = df_final.reset_index()
    print(df_final)

    # Bootstrap confidence intervals
    if compute_CIs:
        per_class_ci, macro_ci, weighted_ci = bootstrap_f1_cis(
            y_true, y_pred_bin, target_names,
            n_bootstraps=n_bootstraps, ci=ci_level, zero_division=0, compute_per_class=compute_per_class_CIs
        )
 
        if compute_per_class_CIs:
            print(f"\n{ci_level}% CI for per-class F1 ({n_bootstraps} bootstraps):")
            for cls in target_names:
                lo, hi = per_class_ci[cls]
                print(f"{cls}: {lo:.3f} - {hi:.3f}")
 
        print(f"\n{ci_level}% CI for macro F1: {macro_ci[0]:.3f} - {macro_ci[1]:.3f}")
        print(f"{ci_level}% CI for weighted F1: {weighted_ci[0]:.3f} - {weighted_ci[1]:.3f}")
 
        # attach the CIs to df_final so they show up in the same table/csv
        ci_lower_col = []
        ci_upper_col = []
        for species in df_final["species"]:
            if species in per_class_ci:
                lo, hi = per_class_ci[species]
            elif species == "macro avg":
                lo, hi = macro_ci
            elif species == "weighted avg":
                lo, hi = weighted_ci
            else:
                lo, hi = (np.nan, np.nan)  # e.g. micro avg / samples avg: not bootstrapped here
            ci_lower_col.append(round(lo, 3) if not np.isnan(lo) else np.nan)
            ci_upper_col.append(round(hi, 3) if not np.isnan(hi) else np.nan)
 
        df_final["f1_ci_lower"] = ci_lower_col
        df_final["f1_ci_upper"] = ci_upper_col


    exit()
    # Generate multilabel confusion matrix
    mlcm = multilabel_confusion_matrix(y_true, y_pred_bin)

    print("\nPer-class Confusion Matrices:")
    for i, matrix in enumerate(mlcm):
        tn, fp, fn, tp = matrix.ravel()
        print(f"\nSpecies: {target_names[i]}")
        print(f"  True Negatives : {tn}")
        print(f"  False Positives: {fp}")
        print(f"  False Negatives: {fn}")
        print(f"  True Positives : {tp}")
    
    # False positives: predicted 1 but actually 0
    false_positives = (y_pred_bin == 1) & (y_true == 0)

    # Initialize co-occurrence matrix
    co_confusion = np.zeros((len(target_names), len(target_names)), dtype=int)

    # Count co-occurrence of false positives and the actual class
    for i in range(len(y_true)):
        for pred_class in np.where(false_positives[i])[0]:
            for true_class in np.where(y_true[i])[0]:
                co_confusion[true_class, pred_class] += 1

    # Convert to DataFrame with labels
    co_df = pd.DataFrame(co_confusion, index=target_names, columns=target_names)
    # co_df.to_csv(f'analysis/co-confusion_{partition}.csv')

    print(co_df)
    # Plotting
    plt.figure(figsize=(14, 12))
    sns.heatmap(co_df, annot=False, fmt="d", cmap="viridis", linewidths=0.5)
    plt.title("Label Misclassification Co-occurrence Matrix\n(True Class → Predicted as)", fontsize=14)
    plt.xlabel("Predicted (False Positive) Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    # plt.savefig(f'analysis/co-confusion_ECOSS-test.png')


### 
# Calculate ranked pair list
###

# Support = number of true positive samples per species
support = y_true.sum(axis=0)

# Normalize FP counts by the true class's support -> confusion rate
co_confusion_rate = co_df.div(support, axis=0)

pairs = []
for i in range(len(target_names)):
    for j in range(i + 1, len(target_names)):
        rate_i_to_j = co_confusion_rate.iloc[i, j]  # true=i, confused as j
        rate_j_to_i = co_confusion_rate.iloc[j, i]  # true=j, confused as i
        pairs.append({
            "species_a": target_names[i],
            "species_b": target_names[j],
            "n_a": int(support[i]),
            "n_b": int(support[j]),
            "rate_a_confused_as_b": round(rate_i_to_j, 3),
            "rate_b_confused_as_a": round(rate_j_to_i, 3),
            "combined_score": round(rate_i_to_j + rate_j_to_i, 3),
        })

df_pairs = pd.DataFrame(pairs).sort_values("combined_score", ascending=False)
# Only keep the pairs where both species hav at least 10 samples in the test set
MIN_SAMPLES = 15
df_pairs = df_pairs[(df_pairs["n_a"] >= MIN_SAMPLES) & (df_pairs["n_b"] >= MIN_SAMPLES)]

# df_pairs.to_csv("analysis/confusion_pairs_ranked.csv", index=False)

print(df_pairs.head(20).to_string(index=False))


### 
# Create network graph
###

# for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
#     n_edges = (df_pairs["combined_score"] >= t).sum()
#     print(f"threshold={t}: {n_edges} edges")

RATE_THRESHOLD = 0.2  # only draw edges where confusion rate exceeds this

G = nx.Graph()

# Add nodes, sized by support
for i, name in enumerate(target_names):
    G.add_node(name, support=int(support[i]))

# Add edges for pairs above threshold, weight = combined confusion score
for _, row in df_pairs.iterrows():
    if row["combined_score"] >= RATE_THRESHOLD:
        G.add_edge(row["species_a"], row["species_b"], weight=row["combined_score"])

print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

# Drop isolated nodes (species with no confusion above threshold) for a cleaner plot
G_plot = G.copy()
G_plot.remove_nodes_from(list(nx.isolates(G_plot)))

plt.figure(figsize=(16, 14))
pos = nx.spring_layout(G_plot, k=1.5, seed=42, weight="weight", iterations=100)
# pos = nx.kamada_kawai_layout(G_plot)

node_sizes = [G_plot.nodes[n]["support"] * 5 for n in G_plot.nodes]
edge_weights = [G_plot[u][v]["weight"] * 20 for u, v in G_plot.edges]

nx.draw_networkx_nodes(G_plot, pos, node_size=node_sizes,
                        node_color="#4C72B0", alpha=0.85)
nx.draw_networkx_edges(G_plot, pos, width=edge_weights,
                        edge_color="gray", alpha=0.5)
nx.draw_networkx_labels(G_plot, pos, font_size=8)

plt.title(f"Species Confusion Network (rate ≥ {RATE_THRESHOLD})", fontsize=14)
plt.axis("off")
plt.tight_layout()
# plt.savefig(f"analysis/confusion_network_ECOSS-test_{RATE_THRESHOLD}.png", dpi=200)
plt.show()