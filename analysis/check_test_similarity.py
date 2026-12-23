import os
import numpy as np
import pandas as pd
import yaml

label_order = [
    "Arcyptera fusca",
    "Cicadetta petryi",
    "Pseudochorthippus parallelus",
    "Tessellana tessellata",
    "Chorthippus apricarius",
    "Nemobius sylvestris",
    "Tettigettula pygmea",
    "Omocestus rufipes",
    "Tibicina picta",
    "Conocephalus fuscus",
    "Euthystira brachyptera",
    "Phaneroptera laticerca",
    "Tibicina nigronervosa",
    "Gryllus bimaculatus",
    "Pholidoptera griseoaptera",
    "Metrioptera saussuriana",
    "Pholidoptera femorata",
    "Roeseliana azami",
    "Myrmeleotettix maculatus",
    "Cicadetta montana",
    "Platycleis albopunctata",
    "Decticus albifrons",
    "Tylopsis lilifolia",
    "Chorthippus saulcyi",
    "Cicada orni",
    "Polysarcus denticauda",
    "Bicolorana bicolor",
    "Tibicina corsica",
    "Eumodicogryllus bordigalensis",
    "Omocestus viridulus",
    "Tibicina haematodes",
    "Pteronemobius heydenii",
    "Metrioptera buyssoni",
    "Uromenus rugosicollis",
    "Omocestus raymondi",
    "Ruspolia nitidula",
    "Ephippiger diurnus",
    "Stenobothrus lineatus",
    "Gryllus campestris",
    "Metrioptera brachyptera",
    "Chorthippus dorsatus",
    "Tibicina quadrisignata",
    "Euchorthippus declivus",
    "Tettigettalna argentata",
    "Euchorthippus elegantulus",
    "Oecanthus pellucens",
    "Tettigonia viridissima",
    "Tettigonia cantans",
    "Lyristes plebejus",
    "Chorthippus jacobsi",
    "Phaneroptera nana",
    "Rhacocleis annulata",
    "Stenobothrus stigmaticus",
    "Platycleis sabulosa",
    "Chorthippus brunneus",
    "Gryllotalpa gryllotalpa",
    "Isophya kraussii",
    "Leptophyes punctatissima",
    "Chorthippus vagans",
    "Decticus verrucivorus",
    "Cicadetta cerdaniensis",
    "Chrysochraon dispar",
    "Conocephalus dorsalis",
    "Cicadetta cantilatrix",
    "Tibicina garricola",
    "Cicada barbara",
    "Cicadetta brevipennis",
    "Cicadatra atra",
    "Dimissalna dimissa",
    "Stethophyma grossum",
    "Phaneroptera falcata",
    "Stauroderus scalaris",
    "Chorthippus biguttulus",
    "Zeuneriana abbreviata",
    "Roeseliana roeselii",
    "Platycleis intermedia",
    "Chorthippus mollis",
    "Yersinella raymondii",
    "Sorapagus catalaunicus",
    "Gomphocerippus rufus",
    "Silence",
    "Buzz",
    "Bird",
]

test_csv = "/path/to/insect_paper/test.csv"
test_df = pd.read_csv(test_csv)
test_df = test_df[["filename"] + label_order]
print(test_df.shape)
print(test_df.head())
# sub = np.array(test_df.drop(columns=["filename"]).values, dtype=float)[:3, :]
sub = test_df[label_order].to_numpy(dtype=float)[:3, :]
print(sub)
print(np.argmax(sub, axis=1))

csv_classes = list(test_df.drop(columns=["filename"]).columns)
# print("CSV index 32:", csv_classes[32])
# print("CSV index 38:", csv_classes[38])

path = "/path/to/insect_paper_europe/results/top3/cnn10/training/InsectSetDSBalanced-96k_Cnn10-32k-T_Adam_0.001_32_epoch_30_None_None_1"
y_pred_probs = pd.read_csv(os.path.join(path, "_test/test_results.csv")).iloc[:, 2:]
y_pred_probs.columns = [f"{col}_pred" for col in y_pred_probs.columns]
y_true = np.load(os.path.join(path, "_test/test_targets.npy"))  
y_indices = np.load(os.path.join(path, "_test/test_indices.npy"))
y_outputs = np.load(os.path.join(path, "_test/test_outputs.npy"))

# print(y_pred_probs.shape)
# print(y_pred_probs.head())

# print(y_true.shape)
# print(y_true[:3, :])
# print(np.argmax(y_true[:3, :], axis=1))
# # print((y_outputs[:5] > 0.5).astype(float))
# # print(y_indices[:5])

# print()
# print()

# print(y_pred_probs.to_numpy(dtype=float))
print(y_pred_probs.iloc[:1, :])

df_test_meta = pd.read_csv("/path/to/EuroInsectNet/test_with_location_metadata.csv")
# print(df_test_meta.shape)
df_test_meta = df_test_meta[["filename"] + label_order + ["recording_file_name", "country_code", "region", "commune", "latitude", "longitude", "recorder"]]
# print(df_test_meta.shape)
# print(df_test_meta.columns)

df_combined = pd.concat([df_test_meta, y_pred_probs], axis=1)
df_combined.to_csv("./test_with_predictions_and_meta.csv", index=False)
print(df_combined.head())