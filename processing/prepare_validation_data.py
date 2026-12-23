import os
import pandas as pd


# validation == 1 & comments | Other Noise == None

# validation == 0 & Svenja == other species 

# validation == 0 & comments == Wind, starker Wind, Regen

# (validation == 0 & comments == Motor, Maschine )

# validation == 0 & comments == Vogelgesang | Vogel

# validation == 0 & comments == Stille / no call | Silence / no call

# df = pd.read_csv("/path/to/segments2/validation_segments_2.csv", sep=";", encoding="latin1")

allowed = [
    'Arcyptera fusca', 'Cicadetta petryi', 'Pseudochorthippus parallelus', 'Tessellana tessellata', 
    'Chorthippus apricarius', 'Nemobius sylvestris', 'Tettigettula pygmea', 'Omocestus rufipes', 'Tibicina picta', 
    'Conocephalus fuscus', 'Euthystira brachyptera', 'Phaneroptera laticerca', 'Tibicina nigronervosa', 'Gryllus bimaculatus', 
    'Pholidoptera griseoaptera', 'Metrioptera saussuriana', 'Pholidoptera femorata', 'Roeseliana azami', 'Myrmeleotettix maculatus', 
    'Cicadetta montana', 'Platycleis albopunctata', 'Decticus albifrons', 'Tylopsis lilifolia', 'Chorthippus saulcyi', 'Cicada orni', 
    'Polysarcus denticauda', 'Bicolorana bicolor', 'Tibicina corsica', 'Eumodicogryllus bordigalensis', 'Omocestus viridulus', 
    'Tibicina haematodes', 'Pteronemobius heydenii', 'Metrioptera buyssoni', 'Uromenus rugosicollis', 'Omocestus raymondi', 'Ruspolia nitidula', 
    'Ephippiger diurnus', 'Stenobothrus lineatus', 'Gryllus campestris', 'Metrioptera brachyptera', 'Chorthippus dorsatus', 'Tibicina quadrisignata', 
    'Euchorthippus declivus', 'Tettigettalna argentata', 'Euchorthippus elegantulus', 'Oecanthus pellucens', 'Tettigonia viridissima', 
    'Tettigonia cantans', 'Lyristes plebejus', 'Chorthippus jacobsi', 'Phaneroptera nana', 'Rhacocleis annulata', 'Stenobothrus stigmaticus', 
    'Platycleis sabulosa', 'Chorthippus brunneus', 'Gryllotalpa gryllotalpa', 'Isophya kraussii', 'Leptophyes punctatissima', 'Chorthippus vagans', 
    'Decticus verrucivorus', 'Cicadetta cerdaniensis', 'Chrysochraon dispar', 'Conocephalus dorsalis', 'Cicadetta cantilatrix', 'Tibicina garricola', 
    'Cicada barbara', 'Cicadetta brevipennis', 'Cicadatra atra', 'Dimissalna dimissa', 'Stethophyma grossum', 'Phaneroptera falcata', 
    'Stauroderus scalaris', 'Chorthippus biguttulus', 'Zeuneriana abbreviata', 'Roeseliana roeselii', 'Platycleis intermedia', 'Chorthippus mollis', 
    'Yersinella raymondii', 'Sorapagus catalaunicus', 'Gomphocerippus rufus', 'Silence', 'Buzz', 'Bird'
]


# Load and concatenate the segment csvs to one dataframe
dfs = []
for segment in [2, 3]:
    df = pd.read_csv(
        f"./processing/validation_data/validation_segments_{segment}_expanded.csv", 
        sep=";", 
        encoding="latin1"
    )
    # Prepare with the correct columns and structure
    df.columns = df.columns = df.columns.str.strip()
    if "comment" not in df.columns:
        df.rename(columns={"Other Noise": "comment"}, inplace=True)
    df = df[["file", "species", "Validation", "Svenja", "comment"]]
    df["comment"] = df["comment"].str.strip()
    df["segment"] = segment
    df["Validation"] = pd.to_numeric(df["Validation"], errors="coerce")
    df["filename"] = df.apply(lambda x: os.path.join(f"segments{segment}", x["species"], x["file"]), axis=1)
    dfs.append(df)

df = pd.concat(dfs, axis=0, ignore_index=True)

# Define unwanted patterns in Svenja column
bad_pattern = r"\?|etc|\+|/|unsicher|auch|extrem leise|eher|fast|könnte|Kleinsäuger|Motor|Motorengeräusche"

# Correct segments
mask_correct = (
    (df["Validation"] == 1) & 
    ((df["comment"] == "") |(df["comment"].isna()))
)
df_correct = df[mask_correct]
mask_clean = ~df_correct["Svenja"].astype(str).str.contains(bad_pattern, case=False, na=False)
df_correct = df_correct[mask_clean]
df_correct["target"] = df_correct["species"]

# Wrong, but other annotated species
mask_wrong = (
    (df["Validation"] == 0) &
    (df["Svenja"].notna() & (df["Svenja"] != "")) & 
    ((df["comment"] == "") |(df["comment"].isna()))
)
df_alternative = df[mask_wrong]
# Remove rows where Svenja contains any of those patterns
mask_clean = ~df_alternative["Svenja"].astype(str).str.contains(bad_pattern, case=False, na=False)
df_alternative = df_alternative[mask_clean]
df_alternative["target"] = df_alternative["Svenja"]


geo_keywords = ["Wind", "Regen", "Regnen"]
# Geophony mask
mask_geo = (
    (df["Validation"] == 0) &
    (df["Svenja"].isna() | (df["Svenja"] == "")) &
    (df["comment"].str.contains("|".join(geo_keywords), na=False))
)
df_geo = df[mask_geo]
df_geo["target"] = "Geophony"

# Bird mask
bird_keywords = ["Vogel", "Vogelgesang", "Vögel"]
mask_bird = (
    (df["Validation"] == 0) &
    (df["Svenja"].isna() | (df["Svenja"] == "")) &
    (df["comment"].str.contains("|".join(bird_keywords), na=False))
) 
df_birds = df[mask_bird]
mask_clean = ~df_birds["comment"].astype(str).str.contains(bad_pattern, case=False, na=False)
df_birds = df_birds[mask_clean]
df_birds["target"] = "Bird"

# Silence mask
silence_keywords = ["Stille / no call", "no call", "Silence / no call"]
mask_silence = (
    (df["Validation"] == 0) &
    (df["Svenja"].isna() | (df["Svenja"] == "")) &
    (df["comment"].str.contains("|".join(silence_keywords), case=False, na=False))
) 
df_silence = df[mask_silence]
# mask_clean = ~df_silence["comment"].astype(str).str.contains(bad_pattern, case=False, na=False)
# df_silence = df_silence[mask_clean]
df_silence["target"] = "Silence"



print("Correct: ", df_correct)
print(df_correct.shape)
df_correct.to_csv("./processing/df_correct.csv", index=False, sep=";")
print("\Alternative: ", df_alternative)
print(df_alternative.shape)
df_alternative.to_csv("./processing/df_alternative.csv", index=False, sep=";")
print("\nBirds: ", df_birds)
print(df_birds.shape)
df_birds.to_csv("./processing/df_birds.csv", index=False, sep=";")
print("\nGeo: ", df_geo)
print(df_geo.shape)
df_geo.to_csv("./processing/df_geo.csv", index=False, sep=";")
print("\nSilence: ", df_silence)
print(df_silence.shape)
df_silence.to_csv("./processing/df_silence.csv", index=False, sep=";")

df = pd.concat([df_correct, df_alternative, df_birds, df_silence], axis=0)
df = df[["filename", "target"]]
df["target"] = df["target"].str.replace(".", " ")

# Get rid of rows with targets that we are not using
mask = df["target"].fillna("").apply(
    lambda x: any(s.strip() in allowed for s in x.split(","))
)
df = df[mask]
df.to_csv("/path/to/Audios_Validation/df.csv", index=False, sep=";")

