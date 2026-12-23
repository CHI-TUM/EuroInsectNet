"""
Find WAV files whose ID (filename without .wav) appears in more than one
species folder, list them, then optionally delete them.

Assumes files have already been renamed to their ID form: XCID.wav, e.g., XC730411.wav

Usage:
    python find_duplicate_ids.py /path/to/XC_data
"""

import argparse
from collections import defaultdict
from pathlib import Path


def find_duplicate_ids(folder: Path) -> None:
    files = list(folder.glob("**/*.wav"))

    if not files:
        print(f"No .wav files found in {folder}")
        return

    # id -> list of paths
    id_to_paths = defaultdict(list)
    for wav in files:
        id_to_paths[wav.stem].append(wav)

    # Keep only IDs that appear in more than one species folder
    duplicates = {
        wav_id: paths
        for wav_id, paths in id_to_paths.items()
        if len({p.parent for p in paths}) > 1
    }

    if not duplicates:
        print("No IDs found across multiple species folders.")
        return

    print(f"Found {len(duplicates)} ID(s) present in multiple species folders:")
    for wav_id, paths in sorted(duplicates.items()):
        print(f"\n  {wav_id}")
        for p in sorted(paths):
            print(f"    {p}")

    answer = input("\nDelete all of the above files? [y/N] ").strip().lower()
    if answer == "y":
        for paths in duplicates.values():
            for p in paths:
                p.unlink()
                print(f"  Deleted: {p}")
        print("Deletion complete.")
    else:
        print("No files deleted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find WAV IDs present in multiple species folders and optionally delete them.")
    parser.add_argument("folder", help="Top-level folder to search (e.g. XC_EUROPEAN)")
    args = parser.parse_args()

    find_duplicate_ids(Path(args.folder))