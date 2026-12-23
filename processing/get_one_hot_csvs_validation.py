"""
Convert single-labelled csv files to one-hot encoded csv files for multi-label classification.
"""

import os
import pandas as pd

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

european_species_list = [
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
    'Yersinella raymondii', 'Sorapagus catalaunicus', 'Gomphocerippus rufus'
]

if __name__=='__main__':
    root = "/path/to/Audios_Validation"

    target_column = "label_normalized"
    splits = ["df"] # Validation data
    
    for split in splits:
        df = pd.read_csv(os.path.join(root, f"{split}.csv"), sep=";")

        df.rename(columns={'target': 'label_normalized'}, inplace=True) 
        df["filename"] = df["filename"].str.replace(f"{root}/", "")

        multilabel_df = df.groupby('filename')[target_column].apply(lambda x: x.unique()).reset_index()
        multilabel_df = multilabel_df.explode(target_column)
        # Create a binary indicator for each annotation
        multilabel_df = multilabel_df.pivot_table(index='filename', columns=target_column, aggfunc='size', fill_value=0)
        # Convert the DataFrame to binary (1 or 0)
        multilabel_df[multilabel_df > 0] = 1

        # Add any missing species columns with 0s
        # for species in dominik_species_list:
        for species in european_species_list:
            if species not in multilabel_df.columns:
                multilabel_df[species] = 0
        multilabel_df.reset_index(inplace=True)

        # Update: Use Silence instead of nocall-empty
        if "Silence" not in multilabel_df.columns:
            multilabel_df["Silence"] = 0
        # Add also the buzz class for consistency
        if "Buzz" not in multilabel_df.columns:
            multilabel_df["Buzz"] = 0
        # Add also the bird class for consistency
        if "Bird" not in multilabel_df.columns:
            multilabel_df["Bird"] = 0
        # multilabel_df = multilabel_df[['filename'] + sorted(dominik_species_list) + ['Silence', 'Buzz', 'Bird']]
        multilabel_df = multilabel_df[['filename'] + sorted(european_species_list) + ['Silence', 'Buzz', 'Bird']]

        # Set 'Silence' to 0 when other labels are active
        nocall_active = multilabel_df["Silence"] == 1
        other_labels_active = multilabel_df.drop(columns=["filename", "Silence"]).sum(axis=1) > 0
        conflict_mask = nocall_active & other_labels_active
        multilabel_df.loc[conflict_mask, "Silence"] = 0

        print("\n",multilabel_df.iloc[:, 1:].sum(axis=0))
        print()
        print(multilabel_df.head(5))
        print(multilabel_df.shape)
        print(multilabel_df.columns)

        multilabel_df.to_csv(os.path.join(root, f"{split}_european_one_hot.csv"), index=False)

    print("Species:\n", list(multilabel_df.columns[1:]))
    print("Num species:\n", len(multilabel_df.columns[1:]))
    print("Num samples without active label: ", sum(multilabel_df.iloc[:, 1:].sum(axis=1) == 0))
