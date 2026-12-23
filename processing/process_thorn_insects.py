import os
import pandas as pd
from glob import glob

dominik_species_list = [
    'Pseudochorthippus parallelus', 'Pseudochorthippus montanus', 'Isophya kraussii', 
    'Leptophyes punctatissima', 'Platycleis albopunctata', 'Ruspolia nitidula', 'Chrysochraon dispar', 
    'Stenobothrus lineatus', 'Conocephalus dorsalis', 'Gryllus campestris', 'Chorthippus apricarius', 
    'Nemobius sylvestris', 'Chorthippus dorsatus', 'Bicolorana bicolor', 'Stethophyma grossum', 
    'Phaneroptera falcata', 'Tettigonia viridissima', 'Omocestus viridulus', 'Tettigonia cantans', 
    'Conocephalus fuscus', 'Euthystira brachyptera', 'Chorthippus biguttulus', 'Roeseliana roeselii', 
    'Chorthippus albomarginatus', 'Pholidoptera griseoaptera', 'Chorthippus mollis', 'Chorthippus brunneus', 
    'Gomphocerippus rufus', 'Gryllotalpa gryllotalpa'
]

mapping_dominik = {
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

european_species_list = list(set(mapping.values()))

root = "/path/to/insects_thorn"
species_thorn = os.listdir(root)
# species_thorn = [x for x in species_thorn if x in dominik_species_list]
species_thorn = [x for x in species_thorn if x in european_species_list]
print(species_thorn, len(species_thorn))
# print("Len Dominik: ", len(dominik_species_list))
print("Len European: ", len(european_species_list))

# print(set(species_thorn).intersection(set(dominik_species_list)))
# print(len(set(species_thorn).intersection(set(dominik_species_list))))
# print(set(species_thorn) - set(dominik_species_list))
thorn_dict = {}
rows=[]
for species in species_thorn:
    filepaths = glob(os.path.join(root, species, "**", "*.mp3"), recursive=True)
    for f in filepaths:
        rows.append({
            # "species_folder": species,
            "segment_filepath": os.path.relpath(f, root),
            "label_normalized": mapping.get(species, species),
            "abspath": f,
            # "filename": os.path.basename(f),
            "original_audio_filepath": os.path.basename(f).split("_L")[0]
        })

df_thorn = pd.DataFrame(rows).sort_values(["label_normalized", "segment_filepath"]).reset_index(drop=True)
# df_thorn.to_csv(os.path.join(root, "only_dominiks.csv"), index=False)
df_thorn.to_csv(os.path.join(root, "only_european.csv"), index=False)
print(f"Species scanned: {len(species_thorn)} | Files: {len(df_thorn)}")
print(df_thorn.head())
print(df_thorn["label_normalized"].value_counts())
#     thorn_dict[species] = filepaths
# df_thorn = pd.DataFrame(thorn_dict)
# print(df_thorn)
