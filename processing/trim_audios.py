### Does only work until 48kHz due to MPEG apparently.


import os
from glob import glob
import librosa
import soundfile as sf

# Root directory with audio files
# root = "/path/to/xc_dominik/default"
root = "/path/to/xc_european"

# Max duration in seconds
# MAX_DURATION = 120  # 2 minutes for Dominik's species
MAX_DURATION = 20 # 20 seconds for the European species, just like for InsectSet459

# Get all .mp3 and .wav files recursively
filepaths = glob(os.path.join(root, "**", "*.mp3"), recursive=True) + \
            glob(os.path.join(root, "**", "*.wav"), recursive=True)

for fp in filepaths:
    print(f"Processing: {fp}")
    try:
        # Load audio with original sampling rate
        y, sr = librosa.load(fp, sr=None)
        print("SR: ", sr)

        # Check duration
        duration = librosa.get_duration(y=y, sr=sr)

        if duration > MAX_DURATION:
            # Trim to 2 minutes
            y = y[:int(MAX_DURATION * sr)]
            print(f"Trimmed to {MAX_DURATION} seconds.")

        # Save the audio back (overwrites the original file)
        if fp.endswith(".mp3"):
            # Convert to wav filename and save as wav
            out_fp = fp.replace(".mp3", ".wav")
            sf.write(out_fp, y, sr)
            os.remove(fp)  # remove original mp3
        else:
            sf.write(fp, y, sr)

    except Exception as e:
        print(f"Failed to process {fp}: {e}")
