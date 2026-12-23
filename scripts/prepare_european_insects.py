import os
import pandas as pd
import numpy as np
import shutil
from tqdm import tqdm

mapping_dom = {
    'Bicolorana bicolor bicolor': 'Bicolorana bicolor',
    'Chorthippus albomarginatus albomarginatus' : 'Chorthippus albomarginatus',
    'Chorthippus apricarius apricarius': 'Chorthippus apricarius',
    'Chorthippus biguttulus biguttulus': 'Chorthippus biguttulus',
    'Chorthippus brunneus brunneus': 'Chorthippus brunneus',
    'Chorthippus dorsatus dorsatus': 'Chorthippus dorsatus',
    'Chorthippus mollis ignifer': 'Chorthippus mollis',
    'Chorthippus mollis mollis': 'Chorthippus mollis',
    'Chrysochraon dispar dispar': 'Chrysochraon dispar',
    'Conocephalus dorsalis': 'Conocephalus dorsalis',
    'Conocephalus fuscus': 'Conocephalus fuscus',
    'Euthystira brachyptera': 'Euthystira brachyptera',
    'Gomphocerippus rufus': 'Gomphocerippus rufus',
    'Gryllotalpa gryllotalpa': 'Gryllotalpa gryllotalpa',
    'Gryllus campestris': 'Gryllus campestris',
    'Isophya kraussii': 'Isophya kraussii',
    'Leptophyes punctatissima': 'Leptophyes punctatissima',
    'Nemobius sylvestris sylvestris': 'Nemobius sylvestris',
    'Omocestus viridulus': 'Omocestus viridulus',
    'Phaneroptera falcata': 'Phaneroptera falcata',
    'Pholidoptera griseoaptera': 'Pholidoptera griseoaptera',
    'Platycleis albopunctata albopunctata': 'Platycleis albopunctata',
    'Pseudochorthippus montanus': 'Pseudochorthippus montanus',
    'Pseudochorthippus parallelus erythropus': 'Pseudochorthippus parallelus',
    'Pseudochorthippus parallelus parallelus': 'Pseudochorthippus parallelus',
    'Roeseliana roeselii': 'Roeseliana roeselii',
    'Ruspolia nitidula nitidula': 'Ruspolia nitidula',
    'Stenobothrus lineatus lineatus': 'Stenobothrus lineatus',
    'Stethophyma grossum': 'Stethophyma grossum',
    'Tettigonia cantans': 'Tettigonia cantans',
    'Tettigonia viridissima': 'Tettigonia viridissima'
}


mapping = {
    "Arcyptera fusca": "Arcyptera fusca",
    "Bicolorana bicolor bicolor": "Bicolorana bicolor",
    "Chorthippus apricarius apricarius": "Chorthippus apricarius",
    "Chorthippus biguttulus biguttulus": "Chorthippus biguttulus",
    "Chorthippus brunneus brunneus": "Chorthippus brunneus",
    "Chorthippus dorsatus dorsatus": "Chorthippus dorsatus",
    "Chorthippus jacobsi": "Chorthippus jacobsi",
    "Chorthippus mollis mollis": "Chorthippus mollis",
    "Chorthippus mollis ignifer": "Chorthippus mollis",
    "Chorthippus saulcyi vicdessossi": "Chorthippus saulcyi",
    "Chorthippus saulcyi moralesi": "Chorthippus saulcyi",
    "Chorthippus saulcyi algoaldensis": "Chorthippus saulcyi",
    "Chorthippus saulcyi daimei": "Chorthippus saulcyi",
    "Chorthippus saulcyi saulcyi": "Chorthippus saulcyi",
    "Chorthippus vagans vagans": "Chorthippus vagans",
    "Chrysochraon dispar dispar": "Chrysochraon dispar",
    "Cicada barbara": "Cicada barbara",
    "Cicada orni": "Cicada orni",
    "Cicadatra atra": "Cicadatra atra",
    "Cicadetta brevipennis litoralis": "Cicadetta brevipennis",
    "Cicadetta brevipennis brevipennis": "Cicadetta brevipennis",
    "Cicadetta cantilatrix": "Cicadetta cantilatrix",
    "Cicadetta cerdaniensis": "Cicadetta cerdaniensis",
    "Cicadetta montana": "Cicadetta montana",
    "Cicadetta petryi": "Cicadetta petryi",
    "Conocephalus dorsalis": "Conocephalus dorsalis",
    "Conocephalus fuscus": "Conocephalus fuscus",
    "Decticus albifrons": "Decticus albifrons",
    "Decticus verrucivorus verrucivorus": "Decticus verrucivorus",
    "Decticus verrucivorus monspeliensis": "Decticus verrucivorus",
    "Dimissalna dimissa": "Dimissalna dimissa",
    "Ephippiger diurnus diurnus": "Ephippiger diurnus",
    "Ephippiger diurnus cunii": "Ephippiger diurnus",
    "Euchorthippus declivus": "Euchorthippus declivus",
    "Euchorthippus elegantulus": "Euchorthippus elegantulus",
    "Eumodicogryllus bordigalensis bordigalensis": "Eumodicogryllus bordigalensis",
    "Euthystira brachyptera": "Euthystira brachyptera",
    "Gomphocerippus rufus": "Gomphocerippus rufus",
    "Gryllotalpa gryllotalpa": "Gryllotalpa gryllotalpa",
    "Gryllus bimaculatus": "Gryllus bimaculatus",
    "Gryllus campestris": "Gryllus campestris",
    "Isophya kraussii": "Isophya kraussii",
    "Leptophyes punctatissima": "Leptophyes punctatissima",
    "Lyristes plebejus": "Lyristes plebejus",
    "Metrioptera brachyptera": "Metrioptera brachyptera",
    "Metrioptera buyssoni": "Metrioptera buyssoni",
    "Metrioptera saussuriana": "Metrioptera saussuriana",
    "Myrmeleotettix maculatus maculatus": "Myrmeleotettix maculatus",
    "Nemobius sylvestris sylvestris": "Nemobius sylvestris",
    "Oecanthus pellucens pellucens": "Oecanthus pellucens",
    "Omocestus raymondi": "Omocestus raymondi",
    "Omocestus rufipes": "Omocestus rufipes",
    "Omocestus viridulus": "Omocestus viridulus",
    "Phaneroptera falcata": "Phaneroptera falcata",
    "Phaneroptera laticerca": "Phaneroptera laticerca",
    "Phaneroptera nana": "Phaneroptera nana",
    "Pholidoptera femorata": "Pholidoptera femorata",
    "Pholidoptera griseoaptera": "Pholidoptera griseoaptera",
    "Platycleis albopunctata albopunctata": "Platycleis albopunctata",
    "Platycleis intermedia intermedia": "Platycleis intermedia",
    "Platycleis sabulosa": "Platycleis sabulosa",
    "Polysarcus denticauda": "Polysarcus denticauda",
    "Pseudochorthippus parallelus parallelus": "Pseudochorthippus parallelus",
    "Pseudochorthippus parallelus erythropus": "Pseudochorthippus parallelus",
    "Pteronemobius heydenii heydenii": "Pteronemobius heydenii",
    "Rhacocleis annulata": "Rhacocleis annulata",
    "Roeseliana azami azami": "Roeseliana azami",
    "Roeseliana azami minor": "Roeseliana azami",
    "Roeseliana roeselii": "Roeseliana roeselii",
    "Ruspolia nitidula nitidula": "Ruspolia nitidula",
    "Sorapagus catalaunicus": "Sorapagus catalaunicus",
    "Stauroderus scalaris scalaris": "Stauroderus scalaris",
    "Stenobothrus lineatus lineatus": "Stenobothrus lineatus",
    "Stenobothrus stigmaticus stigmaticus": "Stenobothrus stigmaticus",
    "Stethophyma grossum": "Stethophyma grossum",
    "Tessellana tessellata tessellata": "Tessellana tessellata",
    "Tettigettalna argentata": "Tettigettalna argentata",
    "Tettigettula pygmea": "Tettigettula pygmea",
    "Tettigonia cantans": "Tettigonia cantans",
    "Tettigonia viridissima": "Tettigonia viridissima",
    "Tibicina corsica fairmairei": "Tibicina corsica",
    "Tibicina corsica corsica": "Tibicina corsica",
    "Tibicina garricola": "Tibicina garricola",
    "Tibicina haematodes": "Tibicina haematodes",
    "Tibicina nigronervosa": "Tibicina nigronervosa",
    "Tibicina picta": "Tibicina picta",
    "Tibicina quadrisignata": "Tibicina quadrisignata",
    "Tylopsis lilifolia": "Tylopsis lilifolia",
    "Uromenus rugosicollis": "Uromenus rugosicollis",
    "Yersinella raymondii": "Yersinella raymondii",
    "Zeuneriana abbreviata": "Zeuneriana abbreviata",
}


valid_species_set = set(mapping.values())
# print("Species: ", species)


# # Get the InsectSet459 csv and load it as df
# subset = "dev"
# path = f"/path/to/InsectSet459/{subset}.csv"
# df = pd.read_csv(path)
# df["species_name"] = df["species_name"].apply(lambda x: x.replace("_", " "))
# df["label_normalized"] = df["species_name"].replace(mapping)
# print(df.head())
# print("Df shape: ", df.shape)

# df_filtered = df[df["label_normalized"].isin(valid_species_set)].copy()
# print(df_filtered.head())
# print("DF filtered shape: ", df_filtered.shape)


# if subset == "train":
#     recordings_root = "/path/to/InsectSet459/Train"
# else:
#     recordings_root = "/path/to/InsectSet459/Validation"

# # Build a map: filename → full path
# file_path_map = {}
# for root, dirs, files in os.walk(recordings_root):
#     for filename in files:
#         file_path_map[filename] = os.path.join(root, filename)

# # Map the audio_segment_file_name column to the full path if found
# df_filtered["filepath"] = df_filtered["file_name"].apply(lambda fname: file_path_map.get(fname, None))

# num_found = df_filtered["filepath"].notna().sum()
# print(f"Found {num_found} of {len(df_filtered)} audio files.")
# num_nan_found = df_filtered["filepath"].isna().sum()
# print(f"Didn't find {num_nan_found} of {len(df_filtered)} audio files.")
# df_nan = df_filtered[df_filtered["filepath"].isna() == True]
# print(df_nan.shape)

# df_filtered = df_filtered.dropna(subset=["filepath"])
# print(df_filtered.head())
# print(df_filtered["filepath"].iloc[0])
# print(df_filtered.shape)

# if subset == "train":
#     dst_folder = "/path/to/insects_dominik/InsectSet459/train"
# else:
#     dst_folder = "/path/to/insects_dominik/InsectSet459/dev"
# os.makedirs(dst_folder, exist_ok=True)
# df_filtered.to_csv(f"/path/to/insects_dominik/InsectSet459/{subset}.csv", index=False)

# # Iterate over file paths and copy them
# for src_path in tqdm(df_filtered["filepath"], desc="Copying files"):
#     if os.path.exists(src_path):
#         filename = os.path.basename(src_path)
#         dst_path = os.path.join(dst_folder, filename)
#         shutil.copy2(src_path, dst_path)
#     else:
#         print(f"Path {src_path} does not exist. Skip...")


# exit()

# Get the EcoSoundSet csv and load it as df
# path = "/path/to/ECOSoundSet/extracted_files-archive/annotated_audio_segments.csv" # previous June version
path = "/path/to/ECOSoundSet/annotated_audio_segments.csv"
df = pd.read_csv(path)
print("Df shape: ", df.shape)
df["label_normalized"] = df["label"].replace(mapping)

# Only get the insects from Dominik
print(df.head())
# print("Unique labels in ECOS: ", sorted(df["label"].unique()))
# print(len(df["label"].unique()))

df_filtered = df[df["label_normalized"].isin(valid_species_set)].copy()
print(df_filtered.head())
print("DF filtered shape: ", df_filtered.shape)


# Now get all corresponding files in the data folder and check whether they exist 
# /path/to/ECOSoundSet/extracted_files-archive/Split_recordings
# Anura_cdbomar12FR_27IV2022_2145_split_16_20.wav

# split_recordings_root = "/path/to/ECOSoundSet/extracted_files-archive/Split_recordings"
split_recordings_root = "/path/to/ECOSoundSet/Split_recordings"

# Build a map: filename → full path
file_path_map = {}
for root, dirs, files in os.walk(split_recordings_root):
    for filename in files:
        file_path_map[filename] = os.path.join(root, filename)

# Map the audio_segment_file_name column to the full path if found
df_filtered["filepath"] = df_filtered["audio_segment_file_name"].apply(lambda fname: file_path_map.get(fname, None))

num_found = df_filtered["filepath"].notna().sum()
print(f"Found {num_found} of {len(df_filtered)} audio files.")
num_nan_found = df_filtered["filepath"].isna().sum()
print(f"Didn't find {num_nan_found} of {len(df_filtered)} audio files.")

df_nan = df_filtered[df_filtered["filepath"].isna() == True]
print(df_nan.shape)

df_filtered = df_filtered.dropna(subset=["filepath"])
print(df_filtered.head())
print(df_filtered["filepath"].iloc[0])
print(df_filtered.shape)


# dst_folder = "/path/to/insects_dominik/EcoSoundSet/recordings"
# dst_folder = "/path/to/ECOSoundSet/recordings_dominik"
dst_folder = "/path/to/ECOSoundSet/recordings_european"

os.makedirs(dst_folder, exist_ok=True)
# df_filtered.to_csv("/path/to/insects_dominik/EcoSoundSet/annotated_audio_segments.csv", index=False)
# df_filtered.to_csv("/path/to/ECOSoundSet/annotated_audio_segments_dominik.csv", index=False)
df_filtered.to_csv("/path/to/ECOSoundSet/annotated_audio_segments_european.csv", index=False)

# Iterate over file paths and copy them
for src_path in tqdm(df_filtered["filepath"], desc="Copying files"):
    if os.path.exists(src_path):
        filename = os.path.basename(src_path)
        dst_path = os.path.join(dst_folder, filename)
        shutil.copy2(src_path, dst_path)
    else:
        print(f"Path {src_path} does not exist. Skip...")