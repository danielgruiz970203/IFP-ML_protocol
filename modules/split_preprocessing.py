import pandas as pd
import numpy as np
import sys
import os

EXTENSIONS = {"tsv":"\t","csv":",","bak":","}



def pre_treatment(ref_file,ifp_file,save_path,fp_types="ifp"):

    extension_ref = ref_file.split(".")[-1]
    separador_ref = EXTENSIONS[extension_ref]
    ref_df = pd.read_csv(ref_file, sep=separador_ref,header = 0)


    df_name, extension = ifp_file.split(".")[0], ifp_file.split(".")[-1]
    separador = EXTENSIONS[extension]
    ifp_df = pd.read_csv(ifp_file, sep =separador)


    ifp_name = ifp_file.split(".")[0].split("_")[-1]
    ifp_type = "tanimoto_cnt" if "_cnt_" in df_name else "tanimoto_bin"
    
    # ----------------------IFP file formatting------------------------
    dicts_list = []
    for idx,row in enumerate(ifp_df["ligand_id"]):
        bits = ifp_df.loc[idx,"on_bits"].split("\t")
        if "bin" in df_name:
            counts_frame = [1]*len(bits)
        else:
            counts_frame = ifp_df.loc[idx,"count"].split("\t")
            
        d = {"molecule_chembl_id": row.split(":")[0]}
        for bit,value in zip(bits,counts_frame):
            Bform = ifp_type.split("_")[-1]
            d[f"{ifp_name}IFP_{Bform}_{bit}"] = value


        dicts_list.append(d)        
    df_ifp = pd.DataFrame(dicts_list)
    # ------------------------------------------------------------------
    # ------IFP file treatment count/binary(activity & Pubchemfp)-------
    if ifp_type == "tanimoto_cnt":
        df_transformed = pd.DataFrame(np.log1p(df_ifp.iloc[:,1:].copy()
                                               .to_numpy(dtype=float)), index=df_ifp["molecule_chembl_id"]).reset_index(drop=False)
        df_transformed.columns = df_ifp.columns
        df_full = pd.merge(ref_df,df_transformed, on="molecule_chembl_id").fillna(0)
    else:    
        df_full = pd.merge(ref_df,df_ifp, on="molecule_chembl_id").fillna(0)
    df_name = os.path.basename(df_name)
    file_name = f"{df_name}_pubchemfp"
    os.makedirs(save_path, exist_ok=True)
    df_full.to_excel(os.path.join(save_path, f"{file_name}.xlsx"),index=False)
    # ------------------------------------------------------------------
    # ----------------X & y split for machine learning------------------
    try:
        ycol=df_full["pKi_value"]
        y_idx = list(df_full.columns).index("pKi_value")
    except:
        ycol=df_full["pEC50_value"]    
        y_idx = list(df_full.columns).index("pEC50_value")
        
    if fp_types == "ifp" :  # ---------------Only Interaction fingerprints--------------
        Xcols = df_full.loc[:, [col for col in df_full.columns if "IFP" in col]]
        return Xcols, ycol,df_full,file_name,df_name,ifp_type
    else:                   # ---------------ALL fingerprints/ descriptors--------------
        Xcols = df_full.iloc[:, y_idx+1:]
        return Xcols, ycol,df_full,file_name,file_name,ifp_type


def main(ref_file,ifp_file,fp_types="ifp"):
    
    pre_treatment(ref_file,ifp_file,fp_types)

if __name__ == "__main__":

    ref_file,ifp_file,fp_types = sys.argv[1], sys.argv[2], sys.argv[3]
    main(ref_file,ifp_file,fp_types="ifp")