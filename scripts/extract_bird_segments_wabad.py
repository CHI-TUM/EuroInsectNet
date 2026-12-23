import os
from pathlib import Path
import pandas as pd
from pydub import AudioSegment

# === Settings ===
input_csv_path = "/path/to/WABAD/pooled_annotations_filtered.csv"  # path to annotation CSV
segment_length_ms = 4 * 1000  # 4 seconds

destination_dir = "/path/to/WABAD/"
output_dir = Path(f"{destination_dir}/segments")
output_dir.mkdir(parents=True, exist_ok=True)
output_metadata_csv = f"{destination_dir}/segmented_metadata.csv"

# === Load Annotations ===
df = pd.read_csv(input_csv_path)
df["Start_ms"] = df["Begin_Time_(s)"] * 1000
df["End_ms"] = df["End_Time_(s)"] * 1000
df["Annotation"] = "Bird"

# # Deduplicate if needed
# df = df.drop_duplicates(subset=["Selection", "filename", "Annotation"])

# === Prepare Output Metadata ===
output_entries = []

# === Process Each Unique Audio File ===
for audio_file in df["filename"].unique():
    if not os.path.exists(audio_file):
        print(f"File not found: {audio_file}")
        continue

    print(f"Processing: {audio_file}")
    try:
        audio = AudioSegment.from_wav(audio_file)
    except Exception as e:
        print(f"Failed to load {audio_file}: {e}")
        continue

    file_annotations = df[df["filename"] == audio_file]
    duration_ms = len(audio)
    num_segments = duration_ms // segment_length_ms + (1 if duration_ms % segment_length_ms else 0)

    for i in range(num_segments):
        seg_start = i * segment_length_ms
        seg_end = min((i + 1) * segment_length_ms, duration_ms)

        segment = audio[seg_start:seg_end]
        segment_filename = f"{Path(audio_file).stem}_seg_{i:04d}.wav"
        segment_path = output_dir / segment_filename
        segment.export(segment_path, format="wav")

        # Find overlapping annotations
        overlapping = file_annotations[
            (file_annotations["Start_ms"] < seg_end) &
            (file_annotations["End_ms"] > seg_start)
        ]

        annotations = ",".join(overlapping["Annotation"].dropna().unique()) if not overlapping.empty else ""

        output_entries.append({
            "segment_filepath": str(segment_path.resolve()),
            "original_audio_filepath": audio_file,
            "annotations": annotations
        })

# === Save Metadata CSV ===
pd.DataFrame(output_entries).to_csv(output_metadata_csv, index=False)
print(f"\nSegmentation complete. Metadata saved to {output_metadata_csv}.")
