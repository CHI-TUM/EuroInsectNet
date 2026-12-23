"""
Color each country on the map by how many samples were recorded there
(darker = more samples, lighter = fewer samples).

Install once:
    pip install pandas geopandas matplotlib cartopy pycountry
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pycountry

# --- Load data ---------------------------------------------------------
CSV_PATH = "/path/to/EuroInsectNet/test_with_location_metadata.csv" 
df = pd.read_csv(CSV_PATH)
print(df.shape)

# --- Count samples per country (using the 2-letter country_code column) ----
# Note: this uses ALL rows with a valid country_code, regardless of whether
# lat/lon are known, since the country is a separate piece of information.
counts_a2 = df["country_code"].astype(str).str.upper()
counts_a2 = counts_a2[counts_a2 != "UNKNOWN"].value_counts()

print("Samples per country (ISO alpha-2):")
print(counts_a2)
print(counts_a2.sum())

# Convert 2-letter -> 3-letter ISO codes. Natural Earth's own ISO_A2 field is
# unreliable for a handful of countries (e.g. France is stored as "-99"), so
# matching on the 3-letter ADM0_A3 code is more robust.
def to_a3(code):
    country = pycountry.countries.get(alpha_2=code)
    return country.alpha_3 if country else None

counts_a3 = counts_a2.copy()
counts_a3.index = [to_a3(c) for c in counts_a3.index]
counts_a3 = counts_a3[counts_a3.index.notna()]

unmatched = counts_a2.index[[to_a3(c) is None for c in counts_a2.index]]
if len(unmatched):
    print(f"\nWarning: could not map these country_code values to ISO alpha-3: "
          f"{list(unmatched)}")

# --- Load country polygons (Natural Earth 1:50m admin-0 countries) ---------
world = gpd.read_file(
    "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"
)
world["sample_count"] = world["ADM0_A3"].map(counts_a3).fillna(0)

# Restrict to a European extent for display (counts themselves stay global)
europe = world.cx[-15:40, 30:72]

# --- Plot --------------------------------------------------------------
fig = plt.figure(figsize=(12, 12))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([-10, 30, 34, 60], crs=ccrs.PlateCarree())

no_data = europe[europe["sample_count"] == 0]
has_data = europe[europe["sample_count"] > 0]

# Countries with zero recorded samples: flat neutral color
no_data.plot(ax=ax, transform=ccrs.PlateCarree(),
             color="#f0efe9", edgecolor="black", linewidth=0.4)

# Countries with samples: shaded darker = more samples.
# LogNorm is used because sample counts are often heavily skewed
# (one or two countries with thousands, others with a handful).
# Switch to mcolors.Normalize(...) instead for a plain linear scale.
has_data.plot(
    ax=ax, transform=ccrs.PlateCarree(),
    column="sample_count",
    cmap="Reds",
    norm=mcolors.LogNorm(vmin=has_data["sample_count"].min(),
                          vmax=has_data["sample_count"].max()),
    edgecolor="black", linewidth=0.4,
    legend=True,
    legend_kwds={"label": "Number of samples (log scale)", "shrink": 0.6},
)

ax.add_feature(cfeature.OCEAN, facecolor="#cfe3f0", zorder=0)

ax.set_title("Recorded samples per country")
plt.savefig("country_map.pdf", dpi=300, bbox_inches="tight")
plt.show()