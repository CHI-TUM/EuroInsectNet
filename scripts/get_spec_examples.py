#!/usr/bin/env python3
"""Copy 3 example audio files for each of 4 cases (0, 1, 2, 3 insect species)
and plot their spectrograms.

Audio lookup: for a CSV filename like  X_split_4_8.wav  the script uses
  1) ROOT/X_split_4_8.wav            if it exists, otherwise
  2) seconds 4-8 of ROOT/X.wav        (the original, unsplit recording).
"""
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no display needed on the server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from math import gcd

from scipy.signal import resample_poly, spectrogram

CSV = "/path/to/insect_paper/dev.csv"
ROOT = Path("/path/to/insect_paper/default")
OUT = Path("/path/to/insects/spec_examples")
N = 3                                    # files per case
SEED = 42                                # change for different random picks
PREFERRED_SINGLE = "Isophya kraussii"    # kept in cases 2-4 if possible
OTHER_COLS = ["Silence", "Buzz", "Bird"]
CLIP_SEC = 4.0                           # expected clip length (s)
MAX_TRIES = 3000                         # max files inspected per pick

SPLIT_RE = re.compile(r"^(.*)_split_(\d+)_(\d+)\.wav$")


def resolve(fname):
    """Return (path, start_s, end_s) or None. start/end are None for whole files."""
    p = ROOT / fname
    if p.is_file():
        return (p, None, None)
    m = SPLIT_RE.match(fname)
    if m:
        orig = ROOT / (m.group(1) + ".wav")
        if orig.is_file():
            return (orig, float(m.group(2)), float(m.group(3)))
    return None


def load(src):
    """Load audio (mono) for a resolved (path, start, end) tuple."""
    path, start, end = src
    sr = sf.info(path).samplerate
    kw = {} if start is None else {"start": int(start * sr), "stop": int(end * sr)}
    y, sr = sf.read(path, **kw)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


df = pd.read_csv(CSV)
species_cols = [c for c in df.columns if c not in ["filename", "Silence", "Buzz", "Bird"]]
df["n_species"] = df[species_cols].sum(axis=1)

# locate audio for every row
df["src"] = df["filename"].apply(resolve)
n_total = len(df)
df = df[df["src"].notna()]
print(f"Audio found for {len(df)}/{n_total} rows in the CSV")
if df.empty:
    print("\nNo audio files found. Expected e.g.:")
    for f in pd.read_csv(CSV)["filename"].head(3):
        print("  ", ROOT / f)
        m = SPLIT_RE.match(f)
        if m:
            print("   or", ROOT / (m.group(1) + ".wav"))
    print("\nCheck ROOT, e.g.:  ls", ROOT, " and  find", ROOT, "-name '*.wav' | head")
    sys.exit(1)


_info_cache = {}


def clip_info(src):
    """(samplerate, duration_s) of a resolved clip."""
    path, start, end = src
    if path not in _info_cache:
        i = sf.info(path)
        _info_cache[path] = (i.samplerate, i.duration)
    sr, dur = _info_cache[path]
    return sr, (dur if start is None else end - start)


def pick_valid(sub, n, prefer=None, target_sr=None, allow_crop=False, exclude=()):
    """Pick up to n rows with a ~CLIP_SEC clip at sample rate target_sr (if given).
    allow_crop: also accept longer whole files and cut the first CLIP_SEC seconds.
    Rows containing species `prefer` are tried first."""
    sub = sub[~sub["filename"].isin(exclude)].sample(frac=1, random_state=SEED)
    if prefer is not None and prefer in sub.columns:
        sub = pd.concat([sub[sub[prefer] == 1], sub[sub[prefer] != 1]])
    good = []
    for _, row in sub.head(MAX_TRIES).iterrows():
        sr, dur = clip_info(row["src"])
        if target_sr is not None and sr != target_sr:
            continue
        if abs(dur - CLIP_SEC) > 0.5:
            path, start, _ = row["src"]
            if not (allow_crop and start is None and dur > CLIP_SEC + 0.5):
                continue
            row = row.copy()
            row["src"] = (path, 0.0, CLIP_SEC)          # cut first CLIP_SEC seconds
        good.append(row)
        if len(good) == n:
            break
    return good


def pick_with_fallback(sub, n, prefer=None, target_sr=None, label=""):
    """Try strict matching first, then relax step by step; never drop a panel silently."""
    good = pick_valid(sub, n, prefer, target_sr)
    stages = [("cutting 4 s windows from longer files", dict(target_sr=target_sr, allow_crop=True))]
    if target_sr is not None:
        stages.append((f"ignoring the sample rate (target {target_sr} Hz)",
                       dict(target_sr=None, allow_crop=True)))
    for desc, kw in stages:
        if len(good) >= n:
            break
        print(f"NOTE [{label}]: only {len(good)}/{n} strictly matching clips; "
              f"trying again by {desc}")
        good += pick_valid(sub, n - len(good), prefer, exclude=[r["filename"] for r in good], **kw)
    if len(good) < n:
        print(f"WARNING [{label}]: only {len(good)}/{n} clips found at all")
    if not good:
        print(f"         rows available for this case: {len(sub)}")
        return pd.DataFrame(columns=list(sub.columns))
    if prefer is not None:
        k = sum(int(r.get(prefer, 0) == 1) for r in good)
        if k < len(good):
            print(f"NOTE [{label}]: only {k}/{len(good)} clips contain {prefer}")
    sr_set = sorted({clip_info(r["src"])[0] for r in good})
    if target_sr is not None and sr_set != [target_sr]:
        print(f"WARNING [{label}]: sample rates {sr_set} differ from {target_sr} Hz; "
              f"that panel's frequency axis will end below the others")
    return pd.DataFrame(good)


cases = {}

# Case 2 first: it defines the sample rate that all other cases should match
cases["case2_one_species"] = pick_with_fallback(df[df["n_species"] == 1], N, PREFERRED_SINGLE,
                                                label="case2")
TARGET_SR = clip_info(cases["case2_one_species"].iloc[0]["src"])[0]
print(f"Using sample rate {TARGET_SR} Hz and ~{CLIP_SEC:.0f} s clips as the target for all cases")

# Case 1: no insect species annotated
# (add `& (df["Buzz"] == 0)` or `& (df["Silence"] == 1)` for cleaner examples)
no_insect = df[df["n_species"] == 0]
cases["case1_no_insect"] = pick_with_fallback(no_insect, N, None, TARGET_SR, label="case1")
if len(cases["case1_no_insect"]) < N or any(
        clip_info(r["src"])[0] != TARGET_SR for _, r in cases["case1_no_insect"].iterrows()):
    srs = pd.Series([clip_info(r["src"])[0] for _, r in no_insect.sample(
        n=min(300, len(no_insect)), random_state=SEED).iterrows()]).value_counts()
    print("Sample rates among (up to 300) no-insect rows:", dict(srs))

for name, k in [("case3_two_species", 2), ("case4_three_species", 3)]:
    cases[name] = pick_with_fallback(df[df["n_species"] == k], N, PREFERRED_SINGLE,
                                     TARGET_SR, label=name[:5])

cases = {k: cases[k] for k in ["case1_no_insect", "case2_one_species",
                                "case3_two_species", "case4_three_species"]}

manifest = []
for case, sub in cases.items():
    dest = OUT / case
    dest.mkdir(parents=True, exist_ok=True)
    if len(sub) < N:
        print(f"WARNING: only {len(sub)} files found for {case}")
    for _, row in sub.iterrows():
        path, start, end = row["src"]
        name = Path(row["filename"]).name
        if start is None:
            shutil.copy2(path, dest / name)
        else:                                  # cut the 4 s window from the original
            y, sr = load(row["src"])
            sf.write(dest / name, y, sr)
        species = [c for c in species_cols if row[c] == 1]
        others = [c for c in OTHER_COLS if row[c] == 1]   # non-insect labels
        manifest.append({
            "case": case, "file": name, "n_species": len(species),
            "species": "; ".join(species), "other_labels": "; ".join(others),
        })
        print(f"{case}: {name}\n    species={species}\n    other={others or 'none'}")

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
print(f"\nDone. Files copied to {OUT}\nManifest: {OUT / 'manifest.csv'}")

# ---------------------------------------------------------------------------
# Spectrogram figures (saved as PDF and PNG)
# ---------------------------------------------------------------------------
CASE_TITLES = {
    "case1_no_insect": "No insect",
    "case2_one_species": "One species",
    "case3_two_species": "Two species",
    "case4_three_species": "Three species",
}


def compute_spec(src):
    y, sr = load(src)
    if sr != TARGET_SR:        # plot-only resampling; adds no content above old Nyquist
        g = gcd(TARGET_SR, sr)
        y = resample_poly(y, TARGET_SR // g, sr // g)
        sr = TARGET_SR
    f, t, Sxx = spectrogram(y, fs=sr, nperseg=1024, noverlap=768, mode="magnitude")
    keep = t <= CLIP_SEC                      # never show more than CLIP_SEC
    return f / 1000.0, t[keep], 20 * np.log10(Sxx[:, keep] + 1e-10)


def plot_grid(n_rows, out_stem):
    # names = list(cases.keys())
    names = ["case2_one_species", "case3_two_species", "case4_three_species"]
    fig, axes = plt.subplots(n_rows, len(names), figsize=(4.5 * len(names), 3.6 * n_rows),
                             squeeze=False, sharey=True)
    specs = {}
    for ci, name in enumerate(names):
        for ri in range(min(n_rows, len(cases[name]))):
            specs[(ri, ci)] = compute_spec(cases[name].iloc[ri]["src"])
    if not specs:
        print("No spectrograms to plot")
        return
    vmax = max(S.max() for _, _, S in specs.values())   # shared colour range
    vmin = vmax - 90

    im = None
    for ri in range(n_rows):
        for ci, name in enumerate(names):
            ax = axes[ri, ci]
            if (ri, ci) not in specs:
                ax.axis("off")
                continue
            row = cases[name].iloc[ri]
            f, t, S = specs[(ri, ci)]
            im = ax.pcolormesh(t, f, S, shading="auto", cmap="magma", vmin=vmin, vmax=vmax,
                               rasterized=True)
            if n_rows == 1:
                ax.set_title(f"({'abcd'[ci]}) {CASE_TITLES[name]}", fontsize=10)
            elif ri == 0:
                ax.set_title(CASE_TITLES[name], fontsize=10)
            if ci == 0:
                ax.set_ylabel("Frequency (kHz)")
            if ri == n_rows - 1:
                ax.set_xlabel("Time (s)")
    for ax in axes.ravel():
        ax.set_ylim(0, max(S_f[0].max() for S_f in specs.values()))
    fig.colorbar(im, ax=axes, label="Magnitude (dB)", shrink=0.9, pad=0.01)
    print(f"\nCaption info for {out_stem}:")
    for ci, name in enumerate(names):
        for ri in range(min(n_rows, len(cases[name]))):
            row = cases[name].iloc[ri]
            sp = [c for c in species_cols if row[c] == 1]
            ot = [c for c in OTHER_COLS if row[c] == 1]
            tag = f"({'abcd'[ci]})" if n_rows == 1 else f"row {ri + 1}, col {ci + 1}"
            print(f"  {tag} {CASE_TITLES[name]}: {', '.join(sp) if sp else '-'}"
                  f"   [other labels: {', '.join(ot) if ot else 'none'}]  ({Path(row['filename']).name}, {clip_info(row['src'])[0]} Hz"
                  f"{', resampled to %d Hz for plotting' % TARGET_SR if clip_info(row['src'])[0] != TARGET_SR else ''})")
    fig.savefig(OUT / f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{out_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / (out_stem + '.pdf')}")


plot_grid(1, "spectrograms_overview")      # 1 example per case, 4 side by side
plot_grid(N, "spectrograms_all_examples")  # all N examples per case (N rows x 4)