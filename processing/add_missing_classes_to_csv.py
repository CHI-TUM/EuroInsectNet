import os
import pandas as pd

ALL_SPECIES = [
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

root = "/path/to/xc_european"
csv_name = "dev"
csv_path = os.path.join(root, f"{csv_name}.csv")
out_path = os.path.join(root, f"{csv_name}_adapted.csv")

df = pd.read_csv(csv_path)
existing_species = [c for c in df.columns if c != "filename"]
missing_species  = [s for s in ALL_SPECIES if s not in existing_species]
print("Missing species: ", missing_species)

# --- Add missing species as zero columns ---
for species in missing_species:
    df[species] = 0

# Enforce consistent column order: filename first, then all species
df = df[["filename"] + ALL_SPECIES]
df.to_csv(out_path, index=False)

# --- Report ---
if missing_species:
    print(f"{len(missing_species)} missing species added:")
else:
    print("No missing species — all columns already present.")