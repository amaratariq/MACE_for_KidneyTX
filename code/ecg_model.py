#!/usr/bin/env python3
# coding: utf-8

import pandas as pd
import os
import pickle as pkl
import sys
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

import torch
from torch.utils.data import DataLoader


from utils.data_loader import ECGDataset
from utils.ecg_classifier import ECG_Classifier
import utils.utililty_functions as utils    
    

def train(data_path, ecg_path, save_dir, batch_size = 64, n_iters = 100, print_every=1,  pos_weight=25, sample=True, metric_name="auroc", lr=1e-5, maximize_metric=True, \
          patience=20, early_stop=False):
    '''
    data_path: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    ecg: dictionary of ecg signals for patients in data
        "Image Name" is the common key to match ecg with the patients in data
    save_dir: where to save the model

    '''
    length = 745  # based on model architecture 
    prev_val_loss = 1e10
    iter = 0

    #data setup
    ecg = pkl.load(open(ecg_path, 'rb'))
    dfkey = pd.read_csv(data_path)
    dfkey['transplantDate'] = pd.to_datetime(dfkey['transplantDate']).dt.date
    print('data frame read', len(dfkey))
    df_train = dfkey.loc[dfkey.split=="train"]
    df_val = dfkey.loc[dfkey.split=="val"]

    datagen_train = ECGDataset(df_train, ecg, length) 
    datagen_val = ECGDataset(df_val, ecg, length) 

    if sample:
        sampler = utils.ImbalancedDatasetSampler(datagen_train)
        train_loader = DataLoader(dataset=datagen_train, sampler=sampler, batch_size=batch_size)
    else:
        train_loader = DataLoader(dataset=datagen_train, shuffle=True, batch_size=batch_size)
    val_loader = DataLoader(dataset=datagen_val,  shuffle=False, batch_size=batch_size)

    #logger
    logger = utils.get_logger(save_dir, "1dcnn_ecg")
    logger.propagate = False
    saver = utils.CheckpointSaver(
        save_dir=save_dir,
        metric_name=metric_name,
        maximize_metric=maximize_metric,
        log=logger,
    )

    #model
    model = ECG_Classifier(verbose = False)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor([pos_weight])).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)

    #train loop
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()
    train_losses = []
    val_losses = []
    while (iter != n_iters) and (not early_stop):
        current_loss=0
        model.train()
        for j, data in enumerate(train_loader):
            data[0] = data[0].to(device)
            data[1] = data[1].to(device)
            output = model(data[0]).reshape(-1)
            loss = criterion(output,data[1].reshape(-1))
            loss.backward()
            optimizer.step()
            current_loss+=loss.item()
        train_losses.append(current_loss)
        if iter % print_every == 0:
            current_loss = 0
            model.eval()
            y_pred = []
            y_true = []
            y_prob= []
            for v, data in enumerate(val_loader):
                data[0] = data[0].to(device)
                data[1] = data[1].to(device)
                output = model(data[0]).reshape(-1)

                loss = criterion(output,data[:][1].reshape(-1))
                
                probs = torch.sigmoid(output).cpu().detach().numpy()  # (batch_size, )
                preds = (probs >=0.5).astype(int)
                y_pred += list(preds)
                y_prob +=list(probs)
                y_true += list(data[1].cpu().detach().numpy().reshape(-1))
                current_loss+=loss.item()
            val_results = utils.eval_dict(y=y_true, 
                                                y_pred=y_pred, 
                                                y_prob=y_prob, 
                                                average='macro',
                                                thresh_search=True)
            val_results["loss"] = current_loss
            val_losses.append(current_loss)
            val_results_str = ", ".join(
                "{}: {:.4f}".format(k, v) for k, v in val_results.items()
            )
            print("VAL - {}".format(val_results_str))
            saver.save(
                    iter, model, optimizer, val_results[metric_name]
                )
            
            if val_results["loss"] < prev_val_loss:
                patience_count = 0
            else:
                patience_count += 1
            prev_val_loss = val_results["loss"]
            # Early stop
            if patience_count == patience:
                early_stop = True
            sys.stdout.flush()
        iter+=1    

    #plotting
    plt.figure(figsize=(10,8))
    plt.title('Loss')
    plt.plot(train_losses, label='train')
    plt.plot(val_losses, label='val')
    plt.legend(fontsize=30)
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "graph.png"))
    print('Plotting done')
    sys.stdout.flush()

def test(data_path, ecg_path, model_path, save_dir, batch_size = 64):
    '''
    data: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    ecg: dictionary of ecg signals for patients in data
        "Image Name" is the common key to match ecg with the patients in data
    model_path: path to model checkpoint
    save_dir: where to store resutls

    ''' 
    length = 745  # based on model architecture 

    #data setup
    ecg = pkl.load(open(ecg_path, 'rb'))
    dfkey = pd.read_csv(data_path)
    dfkey['transplantDate'] = pd.to_datetime(dfkey['transplantDate']).dt.date
    print('data frame read', len(dfkey))
    df_test = dfkey.loc[dfkey.split=="test"]
    datagen_test = ECGDataset(df_test, ecg, length) 
    test_loader = DataLoader(dataset=datagen_test,  shuffle=False, batch_size=batch_size)

    #model
    model = ECG_Classifier(verbose = False)
    best_path = os.path.join(model_path, "best.pth.tar")
    model = utils.load_model_checkpoint(best_path, model) 
    model.eval()

    #logger
    logger = utils.get_logger(save_dir, "1dcnn_ecg")
    logger.propagate = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    y_pred = []
    y_true = []
    y_prob= []
    with torch.no_grad():
        for j, data in enumerate(test_loader):
            data[0] = data[0].to(device)
            output = model(data[0].view(-1,6, length)).reshape(-1)

            probs = torch.sigmoid(output).cpu().detach().numpy()  # (batch_size, )
            preds = (probs >=0.5).astype(int)
            y_pred += list(preds)
            y_prob +=list(probs)
            y_true += list(data[1].numpy().reshape(-1))

    df_test["preds"] = y_pred
    df_test["probs"] = y_prob
    df_test.to_csv(save_dir+'/test_predictions.csv', index=False)
    test_results = utils.eval_dict(y=y_true, 
                                        y_pred=y_pred, 
                                        y_prob=y_prob, 
                                        average='macro',
                                        best_thresh = 0.5)

    test_results_str = ", ".join(
        "{}: {:.4f}".format(k, v) for k, v in test_results.items()
    )
    logger.info("TEST - {}".format(test_results_str))


if __name__ == "__main__":
    '''
    arguments
    1- data_path: path to dataframe
          split -- test, train, val
            CardiacFuture_confirmed -- True/False MACE label
            CardiacHistory -- True/False for MACE before transplant 
            MRN -- patient ID
            transplantDate -- date of transplant
    2- ecg_path: dictionary of ecg signals for patients in data
        "Image Name" is the common key to match ecg with the patients in data
    3- save_dir: where to save the model
    4- do_train: true/false if model needs to be trained
    '''
    print('command line arguments', str(sys.argv))

    data_path = sys.argv[1]
    ecg_path = sys.argv[2]
    save_dir = sys.argv[3]
    do_train = sys.argv[4]=="true"
    
    if do_train:
        train(data_path, ecg_path, save_dir)
    test(data_path, ecg_path, save_dir, save_dir) #save_dir from training is where the model needs to be loaded from; by default, save the results there too



    
'''
python3 ecg_model.py data_path ecg_path save_dir do_train
'''