"""
geocode_communes.py

Adds latitude/longitude columns to your CSV based on the `commune` column,
using OpenStreetMap's free Nominatim geocoder.

USAGE:
    python geocode_communes.py --input your_file.csv --output your_file_geocoded.csv

WHAT IT DOES:
    - Finds every unique (commune, country_code) pair in your data
      (pairing with country_code avoids ambiguity, since some commune
      names exist in more than one country).
    - Geocodes each unique commune once via Nominatim, biased to the
      right country when country_code is available.
    - Tries a couple of fallback query variants if the first attempt fails
      (e.g. adding the region, or dropping accents/apostrophe artifacts).
    - Caches every result (success or failure) to `geocode_cache.json` in
      the working directory, so you can safely re-run the script if it
      gets interrupted, and it will only look up what's still missing.
    - Writes the coordinates back to every row of your CSV that shares
      that commune. Rows with commune == "Unknown" are left untouched
      (their lat/long stay as "Unknown").
    - At the end, prints any communes it could NOT geocode, so you can
      look those up manually and add them to MANUAL_OVERRIDES below.

NOTES ON RATE LIMITING:
    Nominatim's usage policy allows max 1 request/second and asks for a
    descriptive User-Agent. This script respects both. For ~200 unique
    communes this script will take a few minutes to run the first time;
    subsequent runs are instant thanks to the cache.
"""

import argparse
import json
import os
import re
import time
import unicodedata

import pandas as pd
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

CACHE_FILE = "geocode_cache.json"

# ---------------------------------------------------------------------
# If Nominatim can't find a commune automatically, add a manual fix here.
# Format: "Commune Name": (latitude, longitude)
# You can look these up on Wikipedia, Google Maps, or geonames.org and
# paste the coordinates in.
# ---------------------------------------------------------------------
MANUAL_OVERRIDES = {
    "Mazere-de-Neste": (43.07108932946559, 0.5429034977436316),
    "Neuemburg am Rhein": (47.82355489840948, 7.552500775523071),
    "Pegairolles-de-Buege": (43.804711429441774, 3.582960621926535),

    # "Some Tricky Commune": (43.1234, 3.5678),
}


def strip_accents(text: str) -> str:
    """Fallback: remove accents so 'Mèze' -> 'Meze', useful when the
    commune name in the data has lost its accents/apostrophes."""
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def clean_variant(name: str) -> str:
    """Try to repair common artifacts seen in scraped commune names,
    e.g. 'Villar-dArene' -> 'Villar-d Arene', 'Neuemburg' typo left as-is."""
    # insert a space/apostrophe boundary after a lowercase-to-uppercase-run
    # like "dArene" -> "d Arene"
    fixed = re.sub(r"\b([dlDL])([A-Z])", r"\1'\2", name)
    return fixed


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def build_query_variants(commune, country_code, region=None):
    """Yield a sequence of increasingly loose query strings to try."""
    variants = []
    if region and region != "Unknown":
        variants.append(f"{commune}, {region}")
    variants.append(commune)
    variants.append(clean_variant(commune))
    variants.append(strip_accents(commune))
    # de-duplicate while preserving order
    seen = set()
    out = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def geocode_all(pairs, cache):
    geolocator = Nominatim(user_agent="commune_geocoder_script_v1")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1, max_retries=2, error_wait_seconds=5)

    unresolved = []

    for commune, country_code, region in pairs:
        if commune in cache and cache[commune] is not None:
            continue  # already resolved
        if commune in cache and cache[commune] is None:
            # previously failed; still try again in this run in case a
            # variant now works, but don't loop forever across runs
            pass

        cc = None
        if isinstance(country_code, str) and country_code.strip() and country_code != "Unknown":
            cc = country_code.strip().lower()

        found = None
        for query in build_query_variants(commune, cc, region):
            try:
                if cc:
                    result = geocode(query, country_codes=cc, exactly_one=True)
                else:
                    result = geocode(query, exactly_one=True)
            except Exception as e:
                print(f"  [error] '{query}': {e}")
                result = None

            if result:
                found = (result.latitude, result.longitude)
                print(f"  [ok] {commune!r} -> {found}  (matched query: {query!r})")
                break

        cache[commune] = found
        if found is None:
            unresolved.append(commune)
            print(f"  [FAIL] {commune!r} could not be geocoded")

        save_cache(cache)  # save incrementally so progress isn't lost

    return unresolved


def main():
    # python scripts/map_commune.py --input "/path/to/EuroInsectNet/test_with_predictions_and_meta.csv" --output "/path/to/EuroInsectNet/test_with_predictions_geocoded.csv"
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to write output CSV")
    parser.add_argument("--commune-col", default="commune")
    parser.add_argument("--country-col", default="country_code")
    parser.add_argument("--region-col", default="region")
    parser.add_argument("--lat-col", default="latitude")
    parser.add_argument("--lon-col", default="longitude")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    commune_col = args.commune_col
    country_col = args.country_col if args.country_col in df.columns else None
    region_col = args.region_col if args.region_col in df.columns else None

    def is_missing(v):
        if pd.isna(v):
            return True
        s = str(v).strip()
        return s == "" or s.lower() == "unknown"

    lat_present = args.lat_col in df.columns
    lon_present = args.lon_col in df.columns

    def row_needs_geocoding(row):
        if row[commune_col] == "Unknown":
            return False
        lat_missing = (not lat_present) or is_missing(row.get(args.lat_col))
        lon_missing = (not lon_present) or is_missing(row.get(args.lon_col))
        return lat_missing or lon_missing

    mask = df.apply(row_needs_geocoding, axis=1)
    sub = df.loc[mask, [commune_col] + ([country_col] if country_col else []) + ([region_col] if region_col else [])].copy()

    n_skipped = int((df[commune_col] != "Unknown").sum() - mask.sum())
    print(f"{n_skipped} row(s) already have coordinates and will be left untouched.")

    pairs = []
    for commune, group in sub.groupby(commune_col):
        country_code = None
        region = None
        if country_col:
            modes = group[country_col].mode()
            country_code = modes.iloc[0] if not modes.empty else None
        if region_col:
            modes = group[region_col].mode()
            region = modes.iloc[0] if not modes.empty else None
        pairs.append((commune, country_code, region))

    print(f"Found {len(pairs)} unique communes that need geocoding (missing coordinates).\n")

    cache = load_cache()
    unresolved = geocode_all(pairs, cache)

    # Apply manual overrides for anything unresolved (or pre-supplied)
    for commune, latlon in MANUAL_OVERRIDES.items():
        cache[commune] = list(latlon)
    save_cache(cache)

    # Merge lat/lon back into the dataframe.
    # Only fill in geocoded coordinates where a real lat/lon is NOT
    # already present. Anything that already has a usable coordinate is
    # left untouched, even if its commune is known/geocodable.
    def has_existing_coord(row):
        lat = row.get(args.lat_col)
        lon = row.get(args.lon_col)

        def is_missing(v):
            if pd.isna(v):
                return True
            s = str(v).strip()
            return s == "" or s.lower() == "unknown"

        return not is_missing(lat) and not is_missing(lon)

    def get_lat(row):
        if has_existing_coord(row):
            return row[args.lat_col]
        c = row[commune_col]
        if c == "Unknown":
            return row.get(args.lat_col, "Unknown")
        val = cache.get(c)
        return val[0] if val else row.get(args.lat_col, "Unknown")

    def get_lon(row):
        if has_existing_coord(row):
            return row[args.lon_col]
        c = row[commune_col]
        if c == "Unknown":
            return row.get(args.lon_col, "Unknown")
        val = cache.get(c)
        return val[1] if val else row.get(args.lon_col, "Unknown")

    if args.lat_col not in df.columns:
        df[args.lat_col] = "Unknown"
    if args.lon_col not in df.columns:
        df[args.lon_col] = "Unknown"

    df[args.lat_col] = df.apply(get_lat, axis=1)
    df[args.lon_col] = df.apply(get_lon, axis=1)

    df.to_csv(args.output, index=False)
    print(f"\nSaved geocoded CSV to {args.output}")

    still_missing = [c for c in cache if cache[c] is None]
    if still_missing:
        print("\nThe following communes could NOT be geocoded automatically.")
        print("Look up their coordinates manually and add them to MANUAL_OVERRIDES")
        print("at the top of this script, then re-run:\n")
        for c in still_missing:
            print(f"  - {c}")


if __name__ == "__main__":
    main()