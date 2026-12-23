import os
import pandas as pd
import shutil
from tqdm import tqdm

labels_cols = [
    'Arcyptera fusca', 'Cicadetta petryi', 'Pseudochorthippus parallelus', 'Tessellana tessellata',
    'Chorthippus apricarius', 'Nemobius sylvestris', 'Tettigettula pygmea', 'Omocestus rufipes',
    'Tibicina picta', 'Conocephalus fuscus', 'Euthystira brachyptera', 'Phaneroptera laticerca',
    'Tibicina nigronervosa', 'Gryllus bimaculatus', 'Pholidoptera griseoaptera',
    'Metrioptera saussuriana', 'Pholidoptera femorata', 'Roeseliana azami',
    'Myrmeleotettix maculatus', 'Cicadetta montana', 'Platycleis albopunctata',
    'Decticus albifrons', 'Tylopsis lilifolia', 'Chorthippus saulcyi', 'Cicada orni',
    'Polysarcus denticauda', 'Bicolorana bicolor', 'Tibicina corsica',
    'Eumodicogryllus bordigalensis', 'Omocestus viridulus', 'Tibicina haematodes',
    'Pteronemobius heydenii', 'Metrioptera buyssoni', 'Uromenus rugosicollis',
    'Omocestus raymondi', 'Ruspolia nitidula', 'Ephippiger diurnus',
    'Stenobothrus lineatus', 'Gryllus campestris', 'Metrioptera brachyptera',
    'Chorthippus dorsatus', 'Tibicina quadrisignata', 'Euchorthippus declivus',
    'Tettigettalna argentata', 'Euchorthippus elegantulus', 'Oecanthus pellucens',
    'Tettigonia viridissima', 'Tettigonia cantans', 'Lyristes plebejus',
    'Chorthippus jacobsi', 'Phaneroptera nana', 'Rhacocleis annulata',
    'Stenobothrus stigmaticus', 'Platycleis sabulosa', 'Chorthippus brunneus',
    'Gryllotalpa gryllotalpa', 'Isophya kraussii', 'Leptophyes punctatissima',
    'Chorthippus vagans', 'Decticus verrucivorus', 'Cicadetta cerdaniensis',
    'Chrysochraon dispar', 'Conocephalus dorsalis', 'Cicadetta cantilatrix',
    'Tibicina garricola', 'Cicada barbara', 'Cicadetta brevipennis',
    'Cicadatra atra', 'Dimissalna dimissa', 'Stethophyma grossum',
    'Phaneroptera falcata', 'Stauroderus scalaris', 'Chorthippus biguttulus',
    'Zeuneriana abbreviata', 'Roeseliana roeselii', 'Platycleis intermedia',
    'Chorthippus mollis', 'Yersinella raymondii', 'Sorapagus catalaunicus',
    'Gomphocerippus rufus', 'Silence', 'Buzz', 'Bird'
]

root = "/path/to/insect_paper"

split = "train"
df = pd.read_csv(os.path.join(root, f"{split}.csv"))

# Make main paths absolute too
df["filename"] = df["filename"].apply(
    lambda x: os.path.join(root, "default", x)
)

# Additional data: Buzz
buzz_src = "/path/to/insect_paper/buzz_samples"
df_buzz = pd.read_csv(os.path.join(buzz_src, f"{split}.csv"))
df_buzz["filename"] = df_buzz["filename"].apply(
    lambda x: os.path.join(buzz_src, "default", x)
)

# Additional data: Birds
birds_src = "/path/to/WABAD"
df_birds = pd.read_csv(os.path.join(birds_src, f"{split}.csv"))
df_birds["filename"] = df_birds["filename"].apply(
    lambda x: os.path.join(birds_src, "default", x)
)

# Additional data: Validated
validated_src = "/path/to/Audios_Validation"
df_validated = pd.read_csv(os.path.join(validated_src, f"{split}.csv"))
df_validated["filename"] = df_validated["filename"].apply(
    lambda x: os.path.join(validated_src, "default", x)
)

# Combine
df = pd.concat(
    [df, df_buzz, df_birds, df_validated],
    axis=0,
    ignore_index=True
)

# src_dir = os.path.join(root, "default")
dst_root = f"/path/to/birdnet2/insects_european/{split}"
os.makedirs(dst_root, exist_ok=True)
print("dst_root: ", dst_root)


for idx, row in tqdm(df.iterrows(), total=len(df)):
    
    labels = []
    for label_col in labels_cols:
        if row[label_col] == 1:
            labels.append(f"{label_col}_{label_col}")

    if not labels:
        continue

    label = ",".join(labels)

    src_path = row["filename"]
    fn = src_path.replace("/", "-").lstrip("-")

    dst_dir = os.path.join(dst_root, label)
    os.makedirs(dst_dir, exist_ok=True)
    dst_path = os.path.join(dst_dir, fn)

    if os.path.islink(dst_path) or os.path.exists(dst_path):
        os.remove(dst_path)

    os.symlink(src_path, dst_path)
