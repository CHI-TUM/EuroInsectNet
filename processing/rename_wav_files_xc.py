import os
import shutil
import argparse
from pathlib import Path
 
 
def rename_wav_files(folder: Path, recursive: bool = False) -> None:
    pattern = "**/*.wav" if recursive else "*.wav"
    files = list(folder.glob(pattern))
 
    if not files:
        print(f"No .wav files found in {folder}")
        return
 
    for wav in files:
        new_name = wav.name.split("-")[0] + ".wav"
        if new_name == wav.name:
            continue
        new_path = wav.parent / new_name
        if new_path.exists():
            print(f"  SKIP (already exists): {wav.name} -> {new_name}")
            continue
        wav.rename(new_path)
        print(f"  Renamed: {wav.name} -> {new_name}")
 
    print("Done.")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rename .wav files, keeping only the ID before the first hyphen.")
    parser.add_argument("folder", nargs="?", default=".", help="Folder to process (default: current directory)")
    parser.add_argument("--recursive", action="store_true", help="Process all subfolders recursively")
    args = parser.parse_args()
 
    rename_wav_files(Path(args.folder), recursive=args.recursive)
 
