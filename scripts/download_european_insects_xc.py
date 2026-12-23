#!/usr/bin/env python3
"""
Xeno-canto Insect Downloader  —  API v3
Downloads recordings for a hardcoded list of insect species.

Requirements:
    pip install requests tqdm

API key:
    API v3 requires a personal xeno-canto key. 
    Log in at https://xeno-canto.org, go to your Account page, and copy your API key into API_KEY below.

Usage:
    python xeno_canto_downloader.py
"""

import json
import os
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  —  edit this section before running
# ══════════════════════════════════════════════════════════════════════════════

# Your xeno-canto API v3 key (https://xeno-canto.org → Account page)
API_KEY = "YOUR_API_KEY_HERE"

# Species to download — add or remove entries as needed
SPECIES_LIST = ['Arcyptera fusca', 'Cicadetta petryi', 'Pseudochorthippus parallelus', 'Tessellana tessellata', 'Chorthippus apricarius', 'Nemobius sylvestris', 'Tettigettula pygmea', 'Omocestus rufipes', 'Tibicina picta', 'Conocephalus fuscus', 'Euthystira brachyptera', 'Phaneroptera laticerca', 'Tibicina nigronervosa', 'Gryllus bimaculatus', 'Pholidoptera griseoaptera', 'Metrioptera saussuriana', 'Pholidoptera femorata', 'Roeseliana azami', 'Myrmeleotettix maculatus', 'Cicadetta montana', 'Platycleis albopunctata', 'Decticus albifrons', 'Tylopsis lilifolia', 'Chorthippus saulcyi', 'Cicada orni', 'Polysarcus denticauda', 'Bicolorana bicolor', 'Tibicina corsica', 'Eumodicogryllus bordigalensis', 'Omocestus viridulus', 'Tibicina haematodes', 'Pteronemobius heydenii', 'Metrioptera buyssoni', 'Uromenus rugosicollis', 'Omocestus raymondi', 'Ruspolia nitidula', 'Ephippiger diurnus', 'Stenobothrus lineatus', 'Gryllus campestris', 'Metrioptera brachyptera', 'Chorthippus dorsatus', 'Tibicina quadrisignata', 'Euchorthippus declivus', 'Tettigettalna argentata', 'Euchorthippus elegantulus', 'Oecanthus pellucens', 'Tettigonia viridissima', 'Tettigonia cantans', 'Lyristes plebejus', 'Chorthippus jacobsi', 'Phaneroptera nana', 'Rhacocleis annulata', 'Stenobothrus stigmaticus', 'Platycleis sabulosa', 'Chorthippus brunneus', 'Gryllotalpa gryllotalpa', 'Isophya kraussii', 'Leptophyes punctatissima', 'Chorthippus vagans', 'Decticus verrucivorus', 'Cicadetta cerdaniensis', 'Chrysochraon dispar', 'Conocephalus dorsalis', 'Cicadetta cantilatrix', 'Tibicina garricola', 'Cicada barbara', 'Cicadetta brevipennis', 'Cicadatra atra', 'Dimissalna dimissa', 'Stethophyma grossum', 'Phaneroptera falcata', 'Stauroderus scalaris', 'Chorthippus biguttulus', 'Zeuneriana abbreviata', 'Roeseliana roeselii', 'Platycleis intermedia', 'Chorthippus mollis', 'Yersinella raymondii', 'Sorapagus catalaunicus', 'Gomphocerippus rufus']

# Root folder where recordings will be saved
OUTPUT_DIR = "/path/to/xc_european"

# Maximum recordings per species (0 = no limit)
MAX_PER_SPECIES = 0

# Save a metadata.json per species directory?
SAVE_METADATA = True

# Dry-run: search only, no files downloaded?
DRY_RUN = False

# ══════════════════════════════════════════════════════════════════════════════

# API v3 endpoint
XC_API_URL = "https://xeno-canto.org/api/3/recordings"

# Polite delays (seconds)
API_DELAY = 1.0
DL_DELAY  = 0.2


# ── API helpers ────────────────────────────────────────────────────────────────

def search_species(species_name: str, api_key: str) -> list[dict]:
    """
    Fetch all pages of recordings for one species from the xeno-canto API v3.
    Searches by species name only, with no taxonomic group filter.
    """
    recordings = []
    page = 1

    # API v3 requires tag-based queries; sp:"Genus species" searches the full binomial name
    query = f'sp:"{species_name.strip()}"'

    print(f"\n  Searching: {species_name}  (query: {query})")

    while True:
        params = {
            "query": query,
            "key":   api_key,
            "page":  page,
        }

        try:
            response = requests.get(XC_API_URL, params=params, timeout=30)
            response.raise_for_status()
        except requests.HTTPError as e:
            if response.status_code == 401:
                sys.exit("[FATAL] Invalid or missing API key. "
                         "Obtain yours at https://xeno-canto.org (Account page).")
            print(f"  [ERROR] HTTP {response.status_code} for '{species_name}': {e}")
            break
        except requests.RequestException as e:
            print(f"  [ERROR] Request failed for '{species_name}': {e}")
            break

        data = response.json()

        num_recordings = data.get("numRecordings", "0")
        if str(num_recordings) == "0":
            print("  No recordings found.")
            break

        page_recordings = data.get("recordings", [])
        recordings.extend(page_recordings)

        num_pages = int(data.get("numPages", 1))
        print(f"  Page {page}/{num_pages} — {num_recordings} recording(s) total")

        if page >= num_pages:
            break

        page += 1
        time.sleep(API_DELAY)

    return recordings


# ── File helpers ───────────────────────────────────────────────────────────────

def sanitize(name: str) -> str:
    """Strip characters unsafe in file/directory names."""
    return "".join(c if c.isalnum() or c in " ._-()" else "_" for c in name)


def download_recording(recording: dict, output_dir: Path, dry_run: bool = False) -> bool:
    """
    Download one audio file. Returns True on success or if already exists.

    Directory layout:
        <output_dir>/<Genus species>/XC<id>_<recorder>.<ext>
    """
    xc_id     = recording.get("id", "unknown")
    genus     = recording.get("gen", "Unknown")
    sp        = recording.get("sp", "sp")
    file_url  = recording.get("file", "")
    file_name = recording.get("file-name", "")

    if not file_url:
        print(f"  [SKIP] XC{xc_id}: no download URL.")
        return False

    if file_url.startswith("//"):
        file_url = "https:" + file_url

    species_dir = output_dir / sanitize(f"{genus} {sp}")
    species_dir.mkdir(parents=True, exist_ok=True)

    if file_name:
        dest = species_dir / sanitize(file_name)
    else:
        ext      = file_url.split(".")[-1].split("?")[0] or "mp3"
        recorder = sanitize(recording.get("rec", "unknown"))
        dest     = species_dir / f"XC{xc_id}_{recorder}.{ext}"

    if dest.exists():
        print(f"  [EXISTS] {dest.name}")
        return True

    if dry_run:
        print(f"  [DRY-RUN] Would download → {dest}")
        return True

    try:
        with requests.get(file_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as f, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=f"  XC{xc_id}",
                leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
        return True

    except requests.RequestException as e:
        print(f"  [ERROR] XC{xc_id}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def save_metadata(recordings: list[dict], output_dir: Path, species_name: str) -> None:
    """Write recording metadata to a JSON file inside the species directory."""
    parts = species_name.split(None, 1)
    genus = parts[0]
    sp    = parts[1] if len(parts) > 1 else "sp"
    meta_dir  = output_dir / sanitize(f"{genus} {sp}")
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_file = meta_dir / "metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(recordings, f, indent=2, ensure_ascii=False)
    print(f"  Metadata → {meta_file}")




# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Validate API key
    if not API_KEY or API_KEY == "YOUR_API_KEY_HERE":
        sys.exit(
            "[FATAL] Please set your API key.\n"
            "  Edit API_KEY at the top of this script.\n"
            "  Obtain your key at https://xeno-canto.org (Account page)."
        )

    if not SPECIES_LIST:
        sys.exit("[FATAL] SPECIES_LIST is empty. Add species names to the list at the top of the script.")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Xeno-canto API v3 — Orthoptera downloader")
    print(f"Output directory : {output_dir.resolve()}")
    print(f"Species to search: {len(SPECIES_LIST)}")
    if DRY_RUN:
        print("Mode             : DRY-RUN (no files downloaded)")

    total_found = total_downloaded = total_skipped = 0

    for species in SPECIES_LIST:
        print(f"\n{'='*60}\nSpecies: {species}\n{'='*60}")

        recordings = search_species(species, API_KEY)
        if not recordings:
            continue

        total_found += len(recordings)

        if MAX_PER_SPECIES and len(recordings) > MAX_PER_SPECIES:
            print(f"  Limiting to {MAX_PER_SPECIES} of {len(recordings)} recording(s).")
            recordings = recordings[:MAX_PER_SPECIES]

        if SAVE_METADATA:
            save_metadata(recordings, output_dir, species)

        for rec in recordings:
            time.sleep(DL_DELAY)
            ok = download_recording(rec, output_dir, dry_run=DRY_RUN)
            if ok:
                total_downloaded += 1
            else:
                total_skipped += 1

    print(f"\n{'='*60}")
    print("DONE")
    print(f"  Recordings found    : {total_found}")
    print(f"  Downloaded/existing : {total_downloaded}")
    print(f"  Skipped/errors      : {total_skipped}")
    print(f"  Output directory    : {output_dir.resolve()}")


if __name__ == "__main__":
    main()