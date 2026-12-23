import os
import pandas as pd
import librosa
from tqdm import tqdm


def get_split_duration(path, splits=("train", "dev"), audio_subdir="default"):
    """
    Load the given splits for a dataset, concat them, and sum up the audio
    duration (in seconds) of every file referenced in the "filename" column.

    audio_subdir: subfolder appended between `path` and the filename to locate
    the actual audio file (e.g. "default"). Pass None if "filename" already
    gives a path relative to `path` (no extra subfolder).
    """
    dfs = [pd.read_csv(os.path.join(path, f"{split}.csv")) for split in splits]
    df = pd.concat(dfs, axis=0)

    total_duration = 0.0
    clip_durations = []
    missing = []
    for fn in tqdm(df["filename"].values, desc=os.path.basename(path)):
        fp = os.path.join(path, audio_subdir, fn) if audio_subdir else os.path.join(path, fn)
        if not os.path.exists(fp):
            missing.append(fp)
            continue
        audio, sr = librosa.load(fp, sr=None)
        duration = librosa.get_duration(y=audio, sr=sr)
        total_duration += duration
        clip_durations.append(duration)

    if missing:
        print(f"  Warning: {len(missing)} files not found (skipped). "
              f"First missing: {missing[0]}")

    return total_duration, clip_durations, df


if __name__ == "__main__":
    # audio_subdir=None means the "filename" column already contains the path
    # relative to the dataset root (e.g. "segments2/Bicolorana.bicolor/...wav").
    # Adjust per dataset as needed once you know the actual folder layout.
    datapaths = {
        "base": ("/path/to/insect_paper", "default"),
        "freiburg": ("/path/to/Audios_Validation", "default"),
        "wabad": ("/path/to/WABAD", "default"),
        "buzz": ("/path/to/insect_paper/buzz_samples", "default"),
        "xeno-canto": ("/path/to/xc_european", "default"),
        "is459": ("/path/to/InsectSet459", "default"),
    }

    durations = {}
    mean_durations = {}

    for name, (path, audio_subdir) in datapaths.items():
        print(f"\n--- {name} ---")
        total_duration, clip_durations, df = get_split_duration(path, audio_subdir=audio_subdir)
        n_clips = len(clip_durations)
        mean_duration = total_duration / n_clips if n_clips else 0.0
        min_duration = min(clip_durations) if clip_durations else 0.0
        max_duration = max(clip_durations) if clip_durations else 0.0
        durations[name] = total_duration
        mean_durations[name] = mean_duration
        print(f"Total duration {name}: {total_duration:.2f} seconds")
        print(f"Total duration {name}: {total_duration / 3600:.2f} hours")
        print(f"Mean clip duration {name}: {mean_duration:.2f} seconds ({n_clips} clips)")
        print(f"Min/Max clip duration {name}: {min_duration:.2f} s / {max_duration:.2f} s")

        # base dataset breakdown by subset (ECOSoundSet / insects_thorn / silence)
        if name == "base":
            df["header"] = [x.split("/")[0] for x in df["filename"].values]
            for header, df_subset in df.groupby("header"):
                sub_duration = 0.0
                sub_clip_durations = []
                for fn in tqdm(df_subset["filename"].values, desc=f"base/{header}"):
                    fp = os.path.join(path, fn) if audio_subdir is None else os.path.join(path, audio_subdir, fn)
                    if not os.path.exists(fp):
                        continue
                    audio, sr = librosa.load(fp, sr=None)
                    duration = librosa.get_duration(y=audio, sr=sr)
                    sub_duration += duration
                    sub_clip_durations.append(duration)
                sub_n_clips = len(sub_clip_durations)
                sub_mean = sub_duration / sub_n_clips if sub_n_clips else 0.0
                sub_min = min(sub_clip_durations) if sub_clip_durations else 0.0
                sub_max = max(sub_clip_durations) if sub_clip_durations else 0.0
                print(f"  base/{header}: {sub_duration:.2f} s ({sub_duration / 3600:.2f} h), "
                      f"mean {sub_mean:.2f} s, min {sub_min:.2f} s, max {sub_max:.2f} s "
                      f"({sub_n_clips} clips)")

    print("\n--- Summary ---")
    for name, total_duration in durations.items():
        print(f"{name}: {total_duration / 3600:.2f} hours total, "
              f"{mean_durations[name]:.2f} s mean clip duration")