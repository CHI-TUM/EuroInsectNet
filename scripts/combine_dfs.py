import os
import pandas as pd

destination_folder = "/path/to/insect_paper"

thorn_path = "/path/to/insect_paper/default/insects_thorn"
ecoss_path = "/path/to/insect_paper/default/ECOSoundSet"
silence_path = "/path/to/insect_paper/default/silence/EDANSA-2019"

for split in ["train", "dev", "test"]:
    print("Split: ", split)
    if split != "test":
        df_thorn = pd.read_csv(os.path.join(thorn_path, f"{split}.csv"))
        df_thorn["filename"] = "insects_thorn/" + df_thorn["filename"]
        df_silence = pd.read_csv(os.path.join(silence_path, f"{split}.csv"))
        print(df_thorn.shape)
        print(df_silence.shape)

    df_ecoss = pd.read_csv(os.path.join(ecoss_path, f"{split}.csv"))
    print(df_ecoss.shape)

    if split == "test":
        df = df_ecoss
    else:
        assert df_thorn.shape[1] == df_ecoss.shape[1] == df_silence.shape[1]
        df = pd.concat([df_ecoss, df_thorn, df_silence], axis=0)
    
    print(df.shape)

    df.to_csv(os.path.join(destination_folder, f"{split}.csv"), index=False)