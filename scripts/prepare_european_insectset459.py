import os
import pandas as pd
import numpy as np
import shutil
from tqdm import tqdm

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

target_column = "label_normalized"
valid_species_set = set(mapping.values())
european_species_list = list(valid_species_set)
# print("Species: ", species)


# Get the InsectSet459 subset csv and load it as df
root = "/path/to/InsectSet459"
split = "test"
path = f"/path/to/InsectSet459/{split}.csv"

# --- Load ---
df = pd.read_csv(path)
df = df.rename(columns={"file_name": "filename"})
df["species_name"] = df["species_name"].apply(lambda x: x.replace("_", " "))
df[target_column] = df["species_name"].replace(mapping)
print(df.head())
print("Df shape: ", df.shape)

# --- Filter to valid species only ---
df_filtered = df[df[target_column].isin(valid_species_set)].copy()
print(df_filtered.head())
print("DF filtered shape: ", df_filtered.shape)

# --- Build multilabel one-hot ---
multilabel_df = df_filtered.groupby('filename')[target_column].apply(lambda x: x.unique()).reset_index()
multilabel_df = multilabel_df.explode(target_column)
# Create a binary indicator for each annotation
multilabel_df = multilabel_df.pivot_table(index='filename', columns=target_column, aggfunc='size', fill_value=0)
# Convert the DataFrame to binary (1 or 0)
multilabel_df[multilabel_df > 0] = 1

# --- Add missing species columns ---
for species in european_species_list:
    if species not in multilabel_df.columns:
        multilabel_df[species] = 0
multilabel_df.reset_index(inplace=True)

# --- Add background label columns if missing ---
for col in ["Silence", "Buzz", "Bird"]:
    if col not in multilabel_df.columns:
        multilabel_df[col] = 0

# --- Enforce column order ---        
multilabel_df = multilabel_df[['filename'] + sorted(european_species_list) + ['Silence', 'Buzz', 'Bird']]
multilabel_df["filename"] = f"{split}/" + multilabel_df["filename"]

# --- Set 'Silence' to 0 when other labels are active ---
nocall_active = multilabel_df["Silence"] == 1
other_labels_active = multilabel_df.drop(columns=["filename", "Silence"]).sum(axis=1) > 0
conflict_mask = nocall_active & other_labels_active
multilabel_df.loc[conflict_mask, "Silence"] = 0

# --- Report ---
print("\n",multilabel_df.iloc[:, 1:].sum(axis=0))
print(multilabel_df.head(5))
print(multilabel_df.shape)
print("Classes:\n", list(multilabel_df.columns[1:]))
print("Num species: ", len(multilabel_df.columns[1:]))
print("Num samples without active label: ", sum(multilabel_df.iloc[:, 1:].sum(axis=1) == 0))

# --- Save ---
multilabel_df.to_csv(os.path.join(root, f"{split}_one_hot.csv"), index=False)