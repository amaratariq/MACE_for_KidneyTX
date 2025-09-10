import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import OneHotEncoder
from roc_utils import *

from utils.ml_models import train, test


def preprocess(dfkey, df_unos, save_dir=None):
    '''
    dfkey: dataframe with tranplant cases
        split -- test, train, val
        CardiacFuture_confirmed -- True/False MACE label
        CardiacHistory -- True/False for MACE before transplant 
        MRN -- patient ID
        transplantDate -- date of transplant
    df_unos: dataframe with UNOS features
    '''

    df_unos['transplantDate'] = pd.to_datetime(df_unos['Transplant Date']).dt.date
    df_unos = df_unos.sort_values(by='transplantDate')
    df_unos = df_unos.drop_duplicates(subset=['MRN'], keep='first') #keeping first transplant only in case of multiple transplants
    print('patient data read:\t', len(df_unos), len(df_unos.MRN.unique()))

    df_unos = df_unos.fillna('UNKNOWN')
    df_unos['Number of Previous Transplants'] = df_unos['Number of Previous Transplants'].replace({'UNKNOWN': -1})
    df_unos['HLA Mismatch Level'] = df_unos['HLA Mismatch Level'].replace({'UNKNOWN': -1})
    df_unos['CMV IgG'] = df_unos['CMV IgG'].replace({'Not Done': 'UNKNOWN'})
    df_unos['Diabetes at Listing'] = df_unos['Diabetes at Listing'].replace({'Type II': 'Yes', 'Type I':'Yes', 'Type Other':'Yes', 'Type Unknown':'Yes'})
    df_unos['HBV Surface Antibody Total'] = df_unos['HBV Surface Antibody Total'].replace({'Unknown': 'UNKNOWN'})
    df_unos['HCV Serostatus'] = df_unos['HCV Serostatus'].replace({'Not Done': 'UNKNOWN'})
    df_unos['Donor CMV IgG (Living Donor)'] = df_unos['Donor CMV IgG (Living Donor)'].replace({'Not Reported': 'UNKNOWN', 'Not Done': 'UNKNOWN'})
    df_unos['EBV IgG (Deceased Donor)'] = df_unos['EBV IgG (Deceased Donor)'].replace({'Not Done': 'UNKNWON', 'Not Reported': 'UNKNOWN', 'Indeterminate': 'UNKNOWN', 'Pending': 'UNKNOWN'})
    df_unos['Donor History of Diabetes'] = df_unos['Donor History of Diabetes'].replace({'Unknown': 'UNKNOWN',  'Not Reported': 'UNKNOWN'})
    df_unos['Donor History of Cancer (Y/N)'] = df_unos['Donor History of Cancer (Y/N)'].replace({'Unknown': 'UNKNOWN',  'Not Reported': 'UNKNOWN'})
    df_unos['Donor History of Cigarettes in Past (>20 Pack Years)'] = df_unos['Donor History of Cigarettes in Past (>20 Pack Years)'].replace({'Unknown': 'UNKNOWN',  'Not Reported': 'UNKNOWN'})
    df_unos['Donor History of Cocaine Use in Past'] = df_unos['Donor History of Cocaine Use in Past'].replace({'Unknown': 'UNKNOWN',  'Not Reported': 'UNKNOWN'})
    df_unos['Donor History of Hypertension'] = df_unos['Donor History of Hypertension'].replace({'YES, 0-5 YEARS': 'Yes' ,'YES, 6-10 YEARS': 'Yes', 'YES, >10 YEARS': 'Yes', 'YES, UNKNOWN DURATION': 'Yes',
                                                                                            'Not Reported': 'UNKNOWN'})
    df_unos['Donor History of Other Drug Use in Past'] = df_unos['Donor History of Other Drug Use in Past'].replace({'Unknown': 'UNKNOWN',  'Not Reported': 'UNKNOWN'})
    df_unos['Donor HCV Antibody (Deceased Donor)'] = df_unos['Donor HCV Antibody (Deceased Donor)'].replace({'Not Reported': 'UNKNOWN'})
    df_unos['Donor HBV Core Antibody (Living and Deceased)'] = df_unos['Donor HBV Core Antibody (Living and Deceased)'].replace({'Not Done': 'UNKNOWN'})
    df_unos['Donor HBV Surface Antibody Total (Deceased)'] = df_unos['Donor HBV Surface Antibody Total (Deceased)'].replace({'Not Done': 'UNKNOWN', 'Not Reported': 'UNKNOWN'})
    df_unos['Donor HCV Antibody (Living Donor)'] = df_unos['Donor HCV Antibody (Living Donor)'].replace({'Not Done': 'UNKNOWN'})
    df_unos['Donor HCV RIBA (Living Donor)'] = df_unos['Donor HCV RIBA (Living Donor)'].replace({'Not Done': 'UNKNOWN', 'Unknown': 'UNKNOWN', 'Not Reported': 'UNKNOWN'})
    df_unos['Donor HCV RNA (Living Donor)'] = df_unos['Donor HCV RNA (Living Donor)'].replace({'Not Done': 'UNKNOWN', 'Unknown': 'UNKNOWN', 'Not Reported': 'UNKNOWN'})

    df_unos['Race/Ethnicity Category'] = df_unos['Race/Ethnicity Category'].replace({'Amer Ind/Alaska Native': 'UNKNOWN', 'Asian': 'UNKNOWN', 'Multiracial': 'UNKNOWN', 'Native Hawaiian/other Pacific Islander': 'UNKNOWN'})
    df_unos['Donor Race/Ethnicity Category'] = df_unos['Donor Race/Ethnicity Category'].replace({'Donor Amer Ind/Alaska Native': 'UNKNOWN', 'Asian': 'UNKNOWN', 'Multiracial': 'UNKNOWN', 'Native Hawaiian/other Pacific Islander': 'UNKNOWN'})

    mask = df_unos['Primary Diagnosis at Transplant']=='OTHER SPECIFY'
    df_unos.loc[mask, 'Primary Diagnosis at Transplant'] = df_unos.loc[mask, 'Primary Diagnosis at Transplant, Specify']

    mask = df_unos['Previous Malignancy Type at Transplant']==' Other, specify'
    df_unos.loc[mask, 'Previous Malignancy Type at Transplant'] = df_unos.loc[mask, 'Previous Malignancy Type, Specify at Transplant']

    mask = df_unos['Living Donor Relation to Recipient']=='Non-Biological, Other Unrelated Directed Donation: Specify'
    df_unos.loc[mask, 'Living Donor Relation to Recipient'] = df_unos.loc[mask, 'Living Donor Relation to Recipient, Specify']

    df_unos['Transplant Date'] = pd.to_datetime(df_unos['Transplant Date'], format = "%Y-%m-%d", errors = 'ignore') 
    df_unos['Graft Failure  Date'] = pd.to_datetime(df_unos['Graft Failure  Date'], format = "%Y-%m-%d", errors = 'ignore') 
    df_unos['Date of Birth'] = pd.to_datetime(df_unos['Date of Birth'], format = "%Y-%m-%d", errors = 'ignore') 
                                                    
    df_unos['Date GFR Became <=20 Mil/Min (Kidney)'] = pd.to_datetime(df_unos['Date GFR Became <=20 Mil/Min (Kidney)'], format = "%Y-%m-%d", errors = 'ignore')
    df_unos['Date First Dialyzed (TRR)'] = pd.to_datetime(df_unos['Date First Dialyzed (TRR)'], format = "%Y-%m-%d", errors = 'ignore')
    df_unos['Date Began Dialysis (WL)'] = pd.to_datetime(df_unos['Date Began Dialysis (WL)'], format = "%Y-%m-%d", errors = 'ignore')
                                                    
    df_unos['Composite Patient Death Date From OPTN Or Verified From External Sources'] = pd.to_datetime(df_unos['Composite Patient Death Date From OPTN Or Verified From External Sources'], format = "%Y-%m-%d", errors = 'ignore')

    for i,j in df_unos.iterrows():
        dt = df_unos.at[i, 'Transplant Date']
        dial_1st = df_unos.at[i, 'Date First Dialyzed (TRR)']
        dial_begin = df_unos.at[i, 'Date Began Dialysis (WL)']
        death_dt = df_unos.at[i, 'Composite Patient Death Date From OPTN Or Verified From External Sources']
        birth_dt = df_unos.at[i, 'Date of Birth']
        graft_dt = df_unos.at[i, 'Graft Failure  Date']
        if type(dial_1st) is not str:
            df_unos.at[i, 'Date First Dialyzed (TRR)_diff'] = (dt-dial_1st).days
        else:
            df_unos.at[i, 'Date First Dialyzed (TRR)_diff'] = 1e5
        if type(dial_begin) is not str:
            df_unos.at[i, 'Date Began Dialysis (WL)_diff'] = (dt-dial_begin).days
        else:
            df_unos.at[i, 'Date Began Dialysis (WL)_diff'] = 1e5
        if type(death_dt) is not str:
            df_unos.at[i, 'Death Date_diff'] = (death_dt-dt).days
        else:
            df_unos.at[i, 'Death Date_diff'] = 1e5
        if type(graft_dt) is not str:
            df_unos.at[i, 'Graft Failure Date_diff'] = (graft_dt-dt).days
        else:
            df_unos.at[i, 'Graft Failure Date_diff'] = 1e5                                          
        if i%500==0:
            print(i)
    bins = [ 0, 365, 2*365, 3*365, 4*365, 5*365, 6*365, 7*365, 8*365, 9*365, 3650, 1e5]
    df_unos['Date Began Dialysis (WL)_diff_binned'] = pd.cut(df_unos['Date Began Dialysis (WL)_diff'], bins = bins)
    df_unos['Date First Dialyzed (TRR)_diff_binned'] = pd.cut(df_unos['Date First Dialyzed (TRR)_diff'], bins = bins)
    df_unos['Date Began Dialysis (WL)_diff_binned'].value_counts(), df_unos['Date First Dialyzed (TRR)_diff_binned'].value_counts()

    def map_bmi(x):
        if type(x) is str and x == 'UNKNOWN':
            return 'UNKNOWN'
        elif x<=18.5:
            return 'Underweight'
        elif x<=24.9:
            return 'Healthy'
        elif x<=29.9:
            return 'Overweight'
        else:
            return 'Obese'
        
    def map_age(x):
        if type(x) is str and x == 'UNKNOWN':
            return -1
        else:
            return np.floor(x/10)

    df_unos['Age in Years at Transplant_binned'] = df_unos['Age in Years at Transplant'].apply(map_age)
    df_unos['Donor Age_binned'] = df_unos['Donor Age'].apply(map_age)
    df_unos['BMI at Transplant_binned'] = df_unos['BMI at Transplant'].apply(map_bmi)
    
    df_unos['GF_Death_diff'] = df_unos[['Graft Failure Date_diff','Death Date_diff']].min(axis=1)

    df_unos['Donor Weight (Kg)'] = df_unos['Donor Weight (Kg)'].replace({'UNKNOWN':-1})
    bins = [ -10, 0, 25, 2*25, 3*25, 4*25, 5*25, 6*25, 7*25, 8*25, 9*25]
    df_unos['Donor Weight (Kg)_binned'] = pd.cut(df_unos['Donor Weight (Kg)'], bins = bins)


    bins = [-1, 0, 25, 50, 75, 100]
    df_unos['CPRA at Transplant_binned'] = pd.cut(df_unos['CPRA at Transplant'], bins = bins)

    df_unos[ 'Cold Ischemic Time (Hours) (KI,LI)'] = df_unos[ 'Cold Ischemic Time (Hours) (KI,LI)'].replace({'UNKNOWN':-1})
    bins = [ -10, 0, 10, 20, 30, 40, 50, 60]
    df_unos[ 'Cold Ischemic Time (Hours) (KI,LI)_binned'] = pd.cut(df_unos[ 'Cold Ischemic Time (Hours) (KI,LI)'], bins = bins)

    df_unos[ 'Donor Terminal Lab Creatinine'] = df_unos[ 'Donor Terminal Lab Creatinine'].replace({'UNKNOWN':-1})
    bins = [ -5, 0, 5, 10, 15]
    df_unos[ 'Donor Terminal Lab Creatinine_binned'] = pd.cut(df_unos[ 'Donor Terminal Lab Creatinine'], bins = bins)

    df_unos['Most Recent Serum Creatinine at Time of Transplant'] = df_unos['Most Recent Serum Creatinine at Time of Transplant'].replace({'UNKNOWN':-1})
    bins = [-5, 0, 5, 10, 15, 20, 25, 30]
    df_unos['Most Recent Serum Creatinine at Time of Transplant_binned'] = pd.cut(df_unos['Most Recent Serum Creatinine at Time of Transplant'], bins = bins)

    df_unos['Donor Weight (Kg)_binned'].value_counts(), df_unos['CPRA at Transplant_binned'].value_counts(), df_unos[ 'Cold Ischemic Time (Hours) (KI,LI)_binned'].value_counts(),  df_unos[ 'Donor Terminal Lab Creatinine_binned'].value_counts(), df_unos['Most Recent Serum Creatinine at Time of Transplant_binned'].value_counts()

    
    ## features
    discrete_cols = ['Blood Type', 'CMV IgG', 'Gender',  'Functional Status at Transplant', 'Race/Ethnicity Category', 'Status at Transplant', 'EBV Serostatus', 'Diabetes at Listing', 
                    'Primary Diagnosis at Transplant', 'Pretransplant Dialysis at Transplant', 'Kidney Received on Ice or Pump', 'Multi-Organ Transplant?', 
                    'Number of Previous Transplants', 
                    'Medical Condition at Listing', 
                    'Previous Malignancy at Listing', 
                    'Previous Malignancy at Transplant', 'Previous Malignancy Type at Transplant', 'HLA Mismatch Level', 'HIV Serostatus', 'HCV Serostatus', 'HBV Core Antibody', 'HBV Surface Antibody Total',
                    'History of a Previous Transplant Involving Exact Same Organ as Current Transplant', 'Previous Solid Organ Transplant (Any Organ)', 'Kidney Pump Used?',
                    'Age in Years at Transplant_binned', 'BMI at Transplant_binned',  'Donor Age_binned', 'Date Began Dialysis (WL)_diff_binned', 'CPRA at Transplant_binned', 
                    'Cold Ischemic Time (Hours) (KI,LI)_binned', 
                    'Most Recent Serum Creatinine at Time of Transplant_binned',
                    
                    'Donor Blood Type', 'Donor CMV IgG (Living Donor)', 'Donor Gender', 'Donor Race/Ethnicity Category', 'EBV IgG (Living Donor)', 'EBV IgG (Deceased Donor)', 
                    'Donor Type - Deceased or Living', 'Donation After Circulatory Death?', 'Donor History of Diabetes', 'Donor History of Cancer (Y/N)', 
                    'Donor History of Cigarettes in Past (>20 Pack Years)', 'Donor History of Cocaine Use in Past', 'Donor History of Hypertension', 'Donor History of Other Drug Use in Past', 
                    'Donor HCV Antibody (Deceased Donor)', 'Donor HBV Core Antibody (Living and Deceased)', 'Donor HBV Surface Antibody Total (Deceased)', 'Donor HCV Antibody (Living Donor)', 
                    'Donor HCV NAT (Deceased)', 'Donor HCV RIBA (Living Donor)', 'Donor HCV RNA (Living Donor)', 'Donor Weight (Kg)_binned', 'Donor Terminal Lab Creatinine_binned'
                    ]
    
    cols_key = [c for c in dfkey.columns if c not in discrete_cols]
    dfkey = dfkey[cols_key].merge(df_unos[['MRN_formatted', 'transplantDate']+discrete_cols], left_on=['MRN_formatted', 'transplantDate'], right_on = ['MRN_formatted', 'transplantDate'], how='left')

    if save_dir is not None:
        dfkey.to_csv(save_dir+"UNOS_feature_vectors.csv", index=False)
    return dfkey, discrete_cols


if __name__ == "__main__":
    '''
    arguments
    1- data_path: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    2- unos_path: path to csv with UNOS features
        MRN is the common key with data_path csv
    3- save_dir: where to save the model
    4- model_type: lr, rf, xgb, mlp
    5- oversample: tuue/false oversample positive cases for training 
    '''
    print('command line arguments', str(sys.argv))

    data_path = sys.argv[1]
    unos_path = sys.argv[2]
    save_dir = sys.argv[3]
    model_type = sys.argv[4]
    oversample = sys.argv[5]=="true"

    dfkey = pd.read_csv(data_path)
    df_unos = pd.read_csv(unos_path)

    dfkey, discrete_cols = preprocess(dfkey, df_unos)
    to_be_removed = ['Gender_Female','Diabetes at Listing_No', 'Pretransplant Dialysis at Transplant_No', 'Multi-Organ Transplant?_NO', 'Donor CMV IgG (Living Donor)_Negative',
    'Donor Gender_Female', 'EBV Serostatus_Negative', 'Kidney Received on Ice or Pump_Ice', 'Previous Malignancy at Listing_No', 'Previous Malignancy at Transplant_No', 'HIV Serostatus_Positive',
    'HCV Serostatus_Negative',
    'HBV Core Antibody_Negative',
    'HBV Surface Antibody Total_Negative',
    'History of a Previous Transplant Involving Exact Same Organ as Current Transplant_No',
    'Previous Solid Organ Transplant (Any Organ)_No',
    'Kidney Pump Used?_No','Donor CMV IgG (Living Donor)_Negative',
    'EBV IgG (Deceased Donor)_UNKNWON',
    'Donor Type - Deceased or Living_Living Donor',
    'Donation After Circulatory Death?_Yes',
    'Donor History of Diabetes_Yes',
    'Donor History of Cancer (Y/N)_Yes',
    'Donor History of Cigarettes in Past (>20 Pack Years)_Yes',
    'Donor History of Cocaine Use in Past_Yes',
    'Donor History of Hypertension_Yes',
    'Donor History of Other Drug Use in Past_Yes',
    'Donor HCV Antibody (Deceased Donor)_Positive',
    'Donor HBV Core Antibody (Living and Deceased)_Positive',
    'Donor HBV Surface Antibody Total (Deceased)_Positive',
    'Donor HCV Antibody (Living Donor)_Positive',
    'Donor HCV NAT (Deceased)_Positive',
    "Medical Condition at Listing_UNKNOWN"] 
    
    dfkey_train = dfkey.loc[dfkey.split=="train"]
    dfkey_test = dfkey.loc[dfkey.split=="test"]
    dfkey_val = dfkey.loc[dfkey.split=="val"]

    npd_discrete = dfkey_train[discrete_cols].copy().to_numpy()

    #fit encoder and figure out where are unknown categorical types to be removed
    enc = OneHotEncoder(handle_unknown='ignore')
    enc.fit(npd_discrete)
    feature_names = []
    feature_names_wo_unknown = []
    feature_names_for_explainer = {}
    unknown_idx = []
    k = 0
    for i in range(len(discrete_cols)):
        c = discrete_cols[i]
        cats = enc.categories_[i]
        feature_names_for_explainer[i] = []
        for cc in cats:
            feature_names.append(c+'_'+str(cc))
            if cc=='UNKNOWN' or cc=='Unknown' or (type(cc) is str and cc.startswith("(-")) or cc==-1:
                unknown_idx.append(k)
            else:
                if c+'_'+str(cc) not in to_be_removed:
                    feature_names_wo_unknown.append(c+'_'+str(cc))
                    feature_names_for_explainer[i].append(cc)
                else:
                    unknown_idx.append(k)
            k+=1
            
    mat_train = enc.transform(npd_discrete).todense()
    npd_discrete = dfkey_test[discrete_cols].copy().to_numpy()
    mat_test = enc.transform(npd_discrete).todense()
    npd_discrete = dfkey_val[discrete_cols].copy().to_numpy()
    mat_val = enc.transform(npd_discrete).todense()

    mat_train = np.delete(mat_train, unknown_idx, axis=1)
    mat_test = np.delete(mat_test, unknown_idx, axis=1)
    mat_val = np.delete(mat_val, unknown_idx, axis=1)

    y_train = dfkey_train['CardiacFuture_confirmed'].values
    y_test = dfkey_test['CardiacFuture_confirmed'].values
    y_val = dfkey_val['CardiacFuture_confirmed'].values

    clf = train(mat_train,  y_train,  oversample,  save_dir, model_type)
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
python3 unos_model.py data_path unos_path save_dir rf true
'''