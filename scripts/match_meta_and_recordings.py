import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import reverse_geocoder as rg


region_mapping = {
    "Baden-Wuerttemberg": "Baden-Württemberg",
    "Thuringen": "Thuringia",
}

meta_csv = "/path/to/insect_paper/default/ECOSoundSet/recording_metadata.csv"
test_csv = "/path/to/insect_paper/default/ECOSoundSet/test.csv"

df_meta = pd.read_csv(meta_csv)
df_test = pd.read_csv(test_csv)

df_meta["recording_file_name"] = [x.split(".")[0] for x in df_meta["recording_file_name"]]
df_meta_small = df_meta[
    ["recording_file_name", "country_code", "region", "commune", "latitude", "longitude", "recorder"]
]

df_test["recording_file_name"] = [x.split("/")[-1].split("_split")[0] for x in df_test["filename"]]
print(df_test["recording_file_name"].iloc[:10])
test_names = df_test["recording_file_name"].unique()

counter_neg = 0
counter_pos = 0
for tn in test_names:
    if tn not in df_meta_small["recording_file_name"].values:
        print(f"{tn} is not comprised")
        counter_neg += 1
    else:
        counter_pos += 1

print(f"{counter_neg} out of {len(test_names)} are not included!")
print(f"{counter_pos} out of {len(test_names)} are included!")

# Add country_code, region, commune to df_test
df_test_with_meta = df_test.merge(
    df_meta_small,
    on="recording_file_name",
    how="left"
)

# If no country code exists, fetch it based on the lat/lon coordinates, if available
missing_country_mask = (
    df_test_with_meta["country_code"].isna()
    & df_test_with_meta["latitude"].notna()
    & df_test_with_meta["longitude"].notna()
)

if missing_country_mask.any():
    coords = list(
        zip(
            df_test_with_meta.loc[missing_country_mask, "latitude"],
            df_test_with_meta.loc[missing_country_mask, "longitude"],
        )
    )
    results = rg.search(coords)  # offline reverse geocoding, returns list of dicts with 'cc' key
    fetched_codes = [r["cc"] for r in results]
    df_test_with_meta.loc[missing_country_mask, "country_code"] = fetched_codes

    n_fetched = missing_country_mask.sum()
    print(f"Fetched country codes for {n_fetched} rows using coordinates.")

# Replace missing metadata
df_test_with_meta["country_code"] = df_test_with_meta["country_code"].fillna("Unknown")
df_test_with_meta["region"] = df_test_with_meta["region"].fillna("Unknown")
df_test_with_meta["commune"] = df_test_with_meta["commune"].fillna("Unknown")
df_test_with_meta["latitude"] = df_test_with_meta["latitude"].fillna("Unknown")
df_test_with_meta["longitude"] = df_test_with_meta["longitude"].fillna("Unknown")
df_test_with_meta["recorder"] = df_test_with_meta["recorder"].fillna("Unknown")

# Map regions which are the same, but written differently
df_test_with_meta["region"] = (
    df_test_with_meta["region"]
    .str.strip()
)
df_test_with_meta["region"] = (
    df_test_with_meta["region"]
    .replace(region_mapping)
)

print(df_test_with_meta[["filename", "country_code", "region", "commune", "latitude", "longitude", "recorder"]].head())

df_test_with_meta.to_csv("./test_with_location_metadata.csv", index=False)

# print("Different countries: ", len(df_test_with_meta["country_code"].unique()))
# print("Different regions: ", len(df_test_with_meta["region"].unique()))
# print("Different communes: ", len(df_test_with_meta["commune"].unique()))

# print("Country counts: ", df_test_with_meta["country_code"].value_counts())

# print("Region counts: ", df_test_with_meta["region"].value_counts())

# print("Commune counts: ", df_test_with_meta["commune"].value_counts())


# Country counts
country_counts = (
    df_test_with_meta["country_code"]
    .value_counts(dropna=False)
    .reset_index()
)
country_counts.columns = ["country_code", "count"]

country_counts.to_csv(
    "./country_counts.csv",
    index=False
)

# Region counts
region_counts = (
    df_test_with_meta["region"]
    .value_counts(dropna=False)
    .reset_index()
)
region_counts.columns = ["region", "count"]

region_counts.to_csv(
    "./region_counts.csv",
    index=False
)

# Commune counts
commune_counts = (
    df_test_with_meta["commune"]
    .value_counts(dropna=False)
    .reset_index()
)
commune_counts.columns = ["commune", "count"]

commune_counts.to_csv(
    "./commune_counts.csv",
    index=False
)

print(country_counts.head())
print(region_counts.head())
print(commune_counts.head())


### PLOTTING AND STATS ###

# -------------------------
# Country plot
# -------------------------
country_counts_plot = country_counts.sort_values("count", ascending=True)

plt.figure(figsize=(8, 5))
plt.barh(country_counts_plot["country_code"], country_counts_plot["count"])
plt.xlabel("Count")
plt.ylabel("Country code")
plt.title("ECOSS-test - Distribution by country")
plt.tight_layout()
plt.savefig("country_counts_ECOSS.pdf", bbox_inches="tight")
plt.show()


# -------------------------
# Region plot: top 10 only
# -------------------------
top10_regions = region_counts.head(10).sort_values("count", ascending=True)

plt.figure(figsize=(8, 5))
plt.barh(top10_regions["region"], top10_regions["count"])
plt.xlabel("Count")
plt.ylabel("Region")
plt.title("ECOSS-test - Top 10 regions")
plt.tight_layout()
plt.savefig("top10_region_counts_ECOSS.pdf", bbox_inches="tight")
plt.show()


# -------------------------
# Region summary statistics
# -------------------------
region_summary = {
    "unique_regions": region_counts["region"].nunique(),
    "total_samples": region_counts["count"].sum(),
    "median_samples_per_region": region_counts["count"].median(),
    "mean_samples_per_region": region_counts["count"].mean(),
    "min_samples_per_region": region_counts["count"].min(),
    "max_samples_per_region": region_counts["count"].max(),
    "regions_with_one_sample": (region_counts["count"] == 1).sum(),
    "top10_region_sample_share": top10_regions["count"].sum() / region_counts["count"].sum(),
}

print("\nRegion summary:")
for key, value in region_summary.items():
    print(f"{key}: {value}")


# -------------------------
# Commune summary statistics only
# -------------------------
commune_summary = {
    "unique_communes": commune_counts["commune"].nunique(),
    "total_samples": commune_counts["count"].sum(),
    "median_samples_per_commune": commune_counts["count"].median(),
    "mean_samples_per_commune": commune_counts["count"].mean(),
    "min_samples_per_commune": commune_counts["count"].min(),
    "max_samples_per_commune": commune_counts["count"].max(),
    "communes_with_one_sample": (commune_counts["count"] == 1).sum(),
    "top10_commune_sample_share": commune_counts.head(10)["count"].sum() / commune_counts["count"].sum(),
}

print("\nCommune summary:")
for key, value in commune_summary.items():
    print(f"{key}: {value}")