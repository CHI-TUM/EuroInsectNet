import os
import pandas as pd
from glob import glob

"""
path_IS = "/path/to/insects_dominik/InsectSet459"


filenames_xc = {}
for dirpath, dirnames, filenames in os.walk(path_IS):
    for fn in filenames:
        if not (fn.lower().endswith(".mp3") or fn.lower().endswith(".wav")):
            continue
        
        fn_id = fn.split(".")[0].split("_")[-1]
        if "XC" not in fn_id:
            continue
        filenames_xc[fn] = fn_id.replace("XC", "")

print(filenames_xc)
"""

# path_IS = "/path/to/InsectSet459"
# dfs = []
# for split in ["train", "dev", "test"]:
#     df = pd.read_csv(os.path.join(path_IS, f"{split}.csv"))
#     dfs.append(df)

# df_is = pd.concat(dfs, ignore_index=True)

df_is = pd.read_csv("/path/to/InsectSet459/InsectSet459_Train_Val_Test_Annotation.csv")
df_is = df_is.rename(columns={"file_name": "filename"})
df_sub = df_is[df_is['filename'].str.contains("XC")].copy()
df_sub["ID"] = df_sub['filename'].apply(lambda x: x.split(".")[0].split("_XC")[-1].strip())
# df_sub["ID"] = df_sub['filename'].str.extract(r"XC(\d+)\.\w+$")
print(df_sub.head(), df_sub.shape)


# xc_version = "xc_dominik"
xc_version = "xc_european"
path_xc = f"/path/to/{xc_version}/meta_one_hot.csv" # Should contain all downloaded XC files
df_xc = pd.read_csv(path_xc)
df_xc["ID"] = df_xc["filename"].apply(lambda x: x.split(".")[0].split("/")[-1].replace("XC", "").strip())
print(df_xc.head(), df_xc.shape)


df_xc_filtered = df_xc[~df_xc["ID"].isin(df_sub["ID"])].copy()
df_xc_filtered.drop(columns=["ID"], inplace=True)
print(df_xc_filtered.head())
print(df_xc_filtered.shape)

df_xc_filtered.to_csv(f"/path/to/{xc_version}/filtered_one_hot.csv", index=False)



