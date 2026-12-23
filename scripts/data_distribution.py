import os
import pandas as pd
import matplotlib.pyplot as pyplot
import seaborn as sns

target_column = [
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

non_species_columns = ['Silence', 'Buzz', 'Bird']
species_columns = [c for c in target_column if c not in non_species_columns]
 

def summarize_counts(df, label):
    """Given a dataframe with target_column labels, print total + active class counts."""
    counts = df[target_column].sum().astype(int)
 
    active_species = counts[species_columns][counts[species_columns] > 0]
    active_non_species = counts[non_species_columns][counts[non_species_columns] > 0]
 
    print(f"\n{label}: {df.shape[0]} rows")
    print(f"Active species classes: {len(active_species)} / {len(species_columns)}")
    print(f"Active non-species classes ({', '.join(non_species_columns)}): "
          f"{list(active_non_species.index)}")
 
    return counts, set(active_species.index)


def load_split_counts(path):
    """Load train + dev csvs for a dataset dir and return per-split + combined counts."""
    dfs = {}
    for split in ["train", "dev"]:
        csv_path = os.path.join(path, f"{split}.csv")
        dfs[split] = pd.read_csv(csv_path)
 
    df_all = pd.concat(dfs.values(), axis=0)
 
    counts = pd.DataFrame({
        "train": dfs["train"][target_column].sum().astype(int),
        "dev": dfs["dev"][target_column].sum().astype(int),
    })
    counts["train+dev"] = counts["train"] + counts["dev"]
    counts = counts.sort_values("train+dev", ascending=False)
 
    return counts, df_all


if __name__ == "__main__":
    weakly_anno = ['is459', 'xeno-canto']
    strongly_anno = ['base', 'freiburg', 'wabad', 'buzz']

    datapaths = {
        "base": "/path/to/insect_paper",
        # "hlnug": "", # included in base
        # "edansa": "", # included in base
        "freiburg": "/path/to/Audios_Validation",
        "wabad": "/path/to/WABAD",
        "buzz": "/path/to/insect_paper/buzz_samples",
        "xeno-canto": "/path/to/xc_european",
        "is459": "/path/to/InsectSet459"
    }

    all_counts = {}
    active_species_by_dataset = {}

    for name, path in datapaths.items():
        print(f"\nDataset {name}:")
        
        species_counts, df = load_split_counts(path)
        print(df.head(), df.shape)
        print(species_counts)

        # Number of active classes (label sum > 0), species vs. non-species separately
        _, active_species = summarize_counts(df, label=name)
        active_species_by_dataset[name] = active_species


        all_counts[name] = species_counts["train+dev"]
        summed_counts = all_counts[name].sum()
        print("Summed: ", summed_counts)


        # The "base" dataset is made up of three subsets, distinguishable by the
        # first path component of "filename"
        if name == "base":
            df["header"] = [x.split("/")[0] for x in df["filename"].values]
            print(f"\n{name} subsets:")
            print(df["header"].value_counts())
 
            for header, df_subset in df.groupby("header"):
                _, _ = summarize_counts(df_subset, label=f"{name} / {header}")
                print("Df subset shape: ", df_subset.shape)

    
    # Does combining the weakly annotated datasets cover more species than either alone?
    print(f"\nWeakly annotated datasets: {weakly_anno}")
    for name in weakly_anno:
        print(f"  {name}: {len(active_species_by_dataset[name])} active species")
 
    union_species = set.union(*(active_species_by_dataset[name] for name in weakly_anno))
    intersection_species = set.intersection(*(active_species_by_dataset[name] for name in weakly_anno))
    print(f"  Union: {len(union_species)} distinct species")
    print(f"  Intersection: {len(intersection_species)} species present in all of them")
 
    # Species that only appear in one of the weakly annotated datasets, not the others
    for name in weakly_anno:
        others = set.union(*(active_species_by_dataset[n] for n in weakly_anno if n != name))
        unique_to_this = active_species_by_dataset[name] - others
        print(f"  Unique to {name} ({len(unique_to_this)}): {sorted(unique_to_this)}")



    summary = pd.DataFrame(all_counts)
    summary["Total"] = summary.sum(axis = 1)
    summary = summary.sort_values("Total", ascending=False)

    print("\nSummary across all datasets:\n", summary)
        
        

    
