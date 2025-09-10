import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import OneHotEncoder
from roc_utils import *

from utils.ml_models import train, test

def probs_features_from_csvs(dfkey, pth):
    df = pd.read_csv(pth+"train_predictions.csv")
    if "probs_0" in df.columns and "probs_1" is df.columns:
        df = dfkey.loc[dfkey.split=="train"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs_0", "probs_1"]] on = ["MRN", "transplantDate"], how = "left")
        x_train = df[["probs_0", "probs_1"]].to_numpy().float()
    else:
        df = dfkey.loc[dfkey.split=="train"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs"]] on = ["MRN", "transplantDate"], how = "left")
        x_train = np.concatenate((df["probs"].values.reshape(-1,1), (1-df["probs"].values).reshape(-1,1)), axis=1)

    df = pd.read_csv(pth+"test_predictions.csv")
    if "probs_0" in df.columns and "probs_1" is df.columns:
        df = dfkey.loc[dfkey.split=="test"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs_0", "probs_1"]] on = ["MRN", "transplantDate"], how = "left")
        x_test = df[["probs_0", "probs_1"]].to_numpy().float()
    else:
        df = dfkey.loc[dfkey.split=="test"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs"]] on = ["MRN", "transplantDate"], how = "left")
        x_test = np.concatenate((df["probs"].values.reshape(-1,1), (1-df["probs"].values).reshape(-1,1)), axis=1)

    df = pd.read_csv(pth+"val_predictions.csv")
    if "probs_0" in df.columns and "probs_1" is df.columns:
        df = dfkey.loc[dfkey.split=="val"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs_0", "probs_1"]] on = ["MRN", "transplantDate"], how = "left")
        x_val = df[["probs_0", "probs_1"]].to_numpy().float()
    else:
        df = dfkey.loc[dfkey.split=="val"][["MRN", "transplantDate"]].merge(df[["MRN", "transplantDate", "probs"]] on = ["MRN", "transplantDate"], how = "left")
        x_val = np.concatenate((df["probs"].values.reshape(-1,1), (1-df["probs"].values).reshape(-1,1)), axis=1)

    return x_train, x_test, x_val



if __name__ == "__main__":
    '''
    arguments
    1- data_path: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    2,3,4- XX_res_path: folder containing csv files for train, test and val predictions from X data source
        MRN and transplantDate are the common key with data_path csv

    5- save_dir: where to save the model
    6- model_type: lr, rf, xgb, mlp
    7- oversample: tuue/false oversample positive cases for training 
    '''
    print('command line arguments', str(sys.argv))

    data_path = sys.argv[1]
    unos_res_path = sys.argv[2]
    icd_res_path = sys.argv[3]
    ecg_res_path = sys.argv[4]
    save_dir = sys.argv[5]
    model_type = sys.argv[6]
    oversample = sys.argv[7]=="true"

    dfkey = pd.read_csv(data_path)
    dfkey_train = dfkey.loc[dfkey.split=="train"]
    dfkey_test = dfkey.loc[dfkey.split=="test"]
    dfkey_val = dfkey.loc[dfkey.split=="val"]

    x_train_unos, x_test_unos, x_val_unos = probs_features_from_csvs(dfkey, unos_res_path)
    x_train_icd, x_test_icd, x_val_icd = probs_features_from_csvs(dfkey, icd_res_path)
    x_train_ecg, x_test_ecg, x_val_ecg = probs_features_from_csvs(dfkey, ecg_res_path)

    mat_train = np.concatenate((x_train_unos, x_train_icd, x_train_ecg), axis=1)
    mat_test = np.concatenate((x_test_unos, x_test_icd, x_test_ecg), axis=1)
    mat_val = np.concatenate((x_val_unos, x_val_icd, x_val_ecg), axis=1)

    y_train = dfkey_train['CardiacFuture_confirmed'].values
    y_test = dfkey_test['CardiacFuture_confirmed'].values
    y_val = dfkey_val['CardiacFuture_confirmed'].values

    clf = train(mat_train,  y_train,  oversample,  save_dir, model_type, max_depth=3)
    dct = test(clf, mat_train, mat_test, mat_val, y_train, y_test, y_val, save_dir)

    dfkey_train["probs_0"] = dct["probs_train"][:0]
    dfkey_train["probs_1"] = dct["probs_train"][:1] 
    dfkey_test["probs_0"] = dct["probs_test"][:0]
    dfkey_test["probs_1"] = dct["probs_test"][:1] 
    dfkey_val["probs_0"] = dct["probs_val"][:0]
    dfkey_val["probs_1"] = dct["probs_val"][:1] 

    dfkey_train.to_csv(save_dir+"train_predictions.csv", index=False)
    dfkey_test.to_csv(save_dir+"test_predictions.csv", index=False)
    dfkey_val.to_csv(save_dir+"val_predictions.csv", index=False)

'''
python3 icd_model.py data_path unos_res_path icd_res_path ecg_res_path save_dir rf true
'''