import os
import pandas as pd

# species list
european_species_list = [
    'Arcyptera fusca', 'Cicadetta petryi', 'Pseudochorthippus parallelus',
    'Tessellana tessellata', 'Chorthippus apricarius', 'Nemobius sylvestris',
    'Tettigettula pygmea', 'Omocestus rufipes', 'Tibicina picta',
    'Conocephalus fuscus', 'Euthystira brachyptera', 'Phaneroptera laticerca',
    'Tibicina nigronervosa', 'Gryllus bimaculatus', 'Pholidoptera griseoaptera',
    'Metrioptera saussuriana', 'Pholidoptera femorata', 'Roeseliana azami',
    'Myrmeleotettix maculatus', 'Cicadetta montana', 'Platycleis albopunctata',
    'Decticus albifrons', 'Tylopsis lilifolia', 'Chorthippus saulcyi',
    'Cicada orni', 'Polysarcus denticauda', 'Bicolorana bicolor',
    'Tibicina corsica', 'Eumodicogryllus bordigalensis', 'Omocestus viridulus',
    'Tibicina haematodes', 'Pteronemobius heydenii', 'Metrioptera buyssoni',
    'Uromenus rugosicollis', 'Omocestus raymondi', 'Ruspolia nitidula',
    'Ephippiger diurnus', 'Stenobothrus lineatus', 'Gryllus campestris',
    'Metrioptera brachyptera', 'Chorthippus dorsatus', 'Tibicina quadrisignata',
    'Euchorthippus declivus', 'Tettigettalna argentata', 'Euchorthippus elegantulus',
    'Oecanthus pellucens', 'Tettigonia viridissima', 'Tettigonia cantans',
    'Lyristes plebejus', 'Chorthippus jacobsi', 'Phaneroptera nana',
    'Rhacocleis annulata', 'Stenobothrus stigmaticus', 'Platycleis sabulosa',
    'Chorthippus brunneus', 'Gryllotalpa gryllotalpa', 'Isophya kraussii',
    'Leptophyes punctatissima', 'Chorthippus vagans', 'Decticus verrucivorus',
    'Cicadetta cerdaniensis', 'Chrysochraon dispar', 'Conocephalus dorsalis',
    'Cicadetta cantilatrix', 'Tibicina garricola', 'Cicada barbara',
    'Cicadetta brevipennis', 'Cicadatra atra', 'Dimissalna dimissa',
    'Stethophyma grossum', 'Phaneroptera falcata', 'Stauroderus scalaris',
    'Chorthippus biguttulus', 'Zeuneriana abbreviata', 'Roeseliana roeselii',
    'Platycleis intermedia', 'Chorthippus mollis', 'Yersinella raymondii',
    'Sorapagus catalaunicus', 'Gomphocerippus rufus'
]

path = "/path/to/WABAD"
split = "test"
df = pd.read_csv(os.path.join(path, f"{split}.csv"))

keep_cols = ["filename", "Silence", "Buzz", "Bird"]
# keep_cols = ["filename", "Silence"]

# keep only required columns
df = df[keep_cols].copy()

# set labels according to which class we are adjusting
df["Silence"] = 0
df["Buzz"] = 0
df["Bird"] = 1

# add species columns (all 0)
for species in european_species_list:
    df[species] = 0

# reorder columns
df = df[["filename"] + european_species_list + ["Silence", "Buzz", "Bird"]]

df.to_csv(os.path.join(path, f"{split}.csv"), index=False)