import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

test_csv = "/path/to/insect_paper/test.csv"
df = pd.read_csv(test_csv)
print(df.head())

# Exclude filename column
class_cols = df.columns.drop("filename")

# Count occurrences per class
class_counts = df[class_cols].sum()

# Find zero-count classes
zero_classes = class_counts[class_counts == 0]

print("Classes with 0 occurrences:")
print(zero_classes.index.tolist())

# Remove zero-count classes
class_counts = class_counts[class_counts > 0]

# Sort descending
class_counts = class_counts.sort_values(ascending=False)

# Create dataframe
overview = pd.DataFrame({
    "class": class_counts.index,
    "count": class_counts.values
})

# Save class counts to csv
overview.to_csv("class_counts_ECOSS_test.csv", index=False)

print("Saved class counts to: class_counts_ECOSS_test.csv")

# Global statistics
stats = {
    "min": class_counts.min(),
    "max": class_counts.max(),
    "median": class_counts.median(),
    "mean": class_counts.mean(),
    "total": class_counts.sum()
}

print("\nGlobal statistics:")
for k, v in stats.items():
    print(f"{k}: {v}")
    

# Optional visualization
class_counts[class_counts >= 50].plot(
    kind="bar",
    figsize=(18, 5)
)

plt.ylabel("Occurrences")
plt.xlabel("Classes")
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig("./test_distribution_ECOSS.pdf", bbox_inches="tight")
plt.show()

print("Classes with <10 samples:", (class_counts < 10).sum())
print("Classes with <20 samples:", (class_counts < 20).sum())
print("Classes with <50 samples:", (class_counts < 50).sum())
print("Classes with >=50 samples:", (class_counts >= 50).sum())