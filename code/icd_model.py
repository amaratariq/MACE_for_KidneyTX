import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import OneHotEncoder
from roc_utils import *

from utils.ml_models import train, test


    
def find_group_icd10(code, icd10):
    group = ''
    letter = code[0]
    number = code[1:].split('.')[0]
    if number.isnumeric():
        number = (float(number))
        icd_sel = icd10.loc[icd10.SUBGROUP.str.startswith(letter)].copy()
        icd_sel = icd_sel.loc[(icd_sel.START_IDX.str.isnumeric()) & (icd_sel.END_IDX.str.isnumeric())].copy()
        icd_sel = icd_sel.loc[ (icd_sel.START_IDX.astype(float)<=number) & (icd_sel.END_IDX.astype(float)>=number)].copy()
        if len(icd_sel)>0:
            group = icd_sel.at[icd_sel.index[0], 'SUBGROUP']
        else:
            group = 'UNKNOWN'
    else:
        icd_sel = icd10.loc[icd10.SUBGROUP.str.startswith(letter)].copy()
        icd_sel = icd_sel.loc[(icd_sel.START_IDX.str.isnumeric()==False) & (icd_sel.END_IDX.str.isnumeric()==False)].copy()
        numheader = number[:-1]
        icd_sel = icd_sel.loc[(icd_sel.START_IDX.str.startswith(numheader)) & (icd_sel.END_IDX.str.startswith(numheader))].copy()
        if len(icd_sel)>0:
            group = icd_sel.at[icd_sel.index[0], 'SUBGROUP']
        else:
            group = 'UNKNOWN'
    return group

def find_group_icd9(code, ICD9):
    group = ''
    if code[0].isalnum() == False:
        group = 'Not recorded'
    elif code[0].isalpha()==False:
        code = float(code)
        flag = 0
        idx = 0
        while flag == 0 and type(ICD9[idx]['start']) != str:
            end = float(ICD9[idx]['end'])
            start = float(ICD9[idx]['start'])
            if start == end:
                end+=0.99
            if code<=end and code>=start:
                flag = 1
                group = ICD9[idx]['group']
            idx+=1
        if flag == 0:
            group = 'Unknown'
    else:
        if code[0]=='E':
            group = ICD9[-2]['group']
        else:
            group = ICD9[-1]['group']
    return group


def preprocess(dfkey, df_icd, save_dir=None):
    '''
    dfkey: dataframe with tranplant cases
        split -- test, train, val
        CardiacFuture_confirmed -- True/False MACE label
        CardiacHistory -- True/False for MACE before transplant 
        MRN -- patient ID
        transplantDate -- date of transplant
    df_icd: one icd code per row
        MRN is the common key with dfkey
        diagnosisDate - date of icd code
    '''
    # icd9 to 10 mapping
    mapp = pd.read_csv('utils/ICD9_ICD10_mapping.csv', delimiter='|')
    mapp = mapp.drop_duplicates(subset=['ICD9'], keep='first')

    df_icd9 = df_icd.loc[df_icd.DIAGNOSIS_METHOD_CODE.isin(['ICD9', 'ICD-9-CM'])]
    df_icd9 = df_icd9.merge(mapp[['ICD9', 'ICD10']], left_on = 'DIAGNOSIS_CODE', right_on='ICD9', how = 'left')
    df_icd10 = df_icd.loc[df_icd.DIAGNOSIS_METHOD_CODE.isin(['ICD10', 'ICD-10-CM'])]
    df_icd10['ICD10'] = df_icd10.DIAGNOSIS_CODE.values
    df_icd = pd.concat([df_icd9, df_icd10], ignore_index=True)
    df_icd = df_icd.rename(columns = {"ICD10": "DIAGNOSIS_CODE"})

    
    icd10 = pd.read_csv('utils/ICD10_Groups.csv')
    ICD10 = []
    for i,j in icd10.iterrows():
        d = dict()
        d['letter'] = icd10.at[i, 'START_IDX'][0]
        d['start'] = (icd10.at[i, 'START_IDX'][1:])
        d['end'] = (icd10.at[i, 'END_IDX'][1:])
        d['group'] = icd10.at[i, 'SUBGROUP']
        ICD10.append(d)

    ## note needed because of mapping
    # df_ICD9 = pd.read_excel('utils/ICD-9 Groups.xlsx')
    # ICD9 = []
    # for i,j in df_ICD9.iterrows():
    #     d = dict()
    #     d['start'] = df_ICD9.at[i, 'ICD-9 Start']
    #     d['end'] = df_ICD9.at[i, 'ICD-9 End']
    #     d['group'] = df_ICD9.at[i, 'Subgroup No.']
    #     ICD9.append(d)

    dfkey["transplantDate"] = pd.to_datetime(dfkey["transplantDate"]).dt.date
    df_icd["diagnosisDate"] = pd.to_datetime(df_icd["diagnosisDate"]).dt.date
    
    columns = ['MRN', 'trasnplantDate', 'CardiacFuture_confirmed', 'CardiacHistory', 'split']
    features = icd10.SUBGROUP.values
    pd.set_option('mode.chained_assignment', None)
    df_all = dfkey[columns].copy()
    df_all[features] = None
    
    for i,j in df_all.iterrows():
        pid = df_all.at[i, 'MRN']
        dt = df_all.at[i, 'transplantDate']
        temp = df_icd.loc[(df_icd.PATIENT_CLINIC_NUMBER==pid) & (df_icd.diagnosisDate<=dt) ]
        temp2 = temp.drop_duplicates(subset=['DIAGNOSIS_CODE'])
        d = temp['DIAGNOSIS_CODE'].value_counts()
        if len(temp)>0:
            temp2['SUBGROUPS'] = temp2['DIAGNOSIS_CODE'].apply(find_group_icd10) 
            for ii, jj in temp2.iterrows():
                df_all.at[idx, temp2.at[ii, 'SUBGROUPS']] = d[temp2.at[ii, 'DIAGNOSIS_CODE']]
        idx+=1

    if save_dir is not None:
        df_all.to_csv(save_dir+'ICD9_10_feature_vectors.csv')

    features = [c for c in features if c[0] not in 'RSTUVWXYZ']
    return df_all, features


if __name__ == "__main__":
    '''
    arguments
    1- data_path: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    2- icd_path: path to csv with UNOS features
        MRN is the common key with data_path csv
    3- save_dir: where to save the model
    4- model_type: lr, rf, xgb, mlp
    5- oversample: tuue/false oversample positive cases for training 
    '''
    print('command line arguments', str(sys.argv))

    data_path = sys.argv[1]
    icd_path = sys.argv[2]
    save_dir = sys.argv[3]
    model_type = sys.argv[4]
    oversample = sys.argv[5]=="true"

    dfkey = pd.read_csv(data_path)
    df_icd = pd.read_csv(icd_path)

    dfkey, discrete_cols = preprocess(dfkey, df_icd)
    
    dfkey_train = dfkey.loc[dfkey.split=="train"]
    dfkey_test = dfkey.loc[dfkey.split=="test"]
    dfkey_val = dfkey.loc[dfkey.split=="val"]

    npd_discrete = dfkey_train[discrete_cols].copy().to_numpy()

    mat_train = dfkey_train[discrete_cols].fillna(0).to_numpy().astype('float32')
    mat_test = dfkey_test[discrete_cols].fillna(0).to_numpy().astype('float32')
    mat_val = dfkey_val[discrete_cols].fillna(0).to_numpy().astype('float32')

    y_train = dfkey_train['CardiacFuture_confirmed'].values
    y_test = dfkey_test['CardiacFuture_confirmed'].values
    y_val = dfkey_val['CardiacFuture_confirmed'].values

    clf = train(mat_train,  y_train,  oversample,  save_dir, model_type, max_depth=2)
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
python3 icd_model.py data_path icd_path save_dir rf true
'''