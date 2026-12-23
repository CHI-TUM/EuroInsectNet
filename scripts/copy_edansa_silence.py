import os
import pandas as pd
import shutil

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

path = "/path/to/coarse/EDANSA-2019"
src_dir = os.path.join(path, "default")
dest_dir = "/path/to/insect_paper/default/silence/EDANSA-2019"
os.makedirs(dest_dir, exist_ok=True)

for split in ["train.csv", "dev.csv", "test.csv"]:
    print(f"\n{split}")
    df = pd.read_csv(os.path.join(path, split))
    print(df.shape)
    df = df.rename(columns={"Clip Path": "filename"})
    df = df[(df["Sil"] == 1)]
    df = df[["filename"]]

    for fn in df["filename"].values:
        fp_src = os.path.join(src_dir, fn)
        fp_dst = os.path.join(dest_dir, fn)
        os.makedirs(os.path.dirname(fp_dst), exist_ok=True)

        shutil.copy(fp_src, fp_dst)
    
    # Create annotations
    for species in dominik_species_list:
        df[species] = 0
    df["Silence"] = 1
    print(df.head(5))
    df.to_csv(os.path.join(dest_dir, split), index=False)