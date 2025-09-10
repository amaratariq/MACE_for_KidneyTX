import numpy as np
import pickle as pkl
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve, auc, brier_score_loss, fbeta_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import xgboost as xgb
from imblearn.over_sampling import RandomOverSampler
from collections import Counter


def train(mat_train,  y_train, oversample,  save_dir, model_type, hidden_layer_sizes = [8], max_depth=5):
    '''
    mat: numpy matrices of features
    y: label arrays
    oversample: True/False if postive cases need to be oversampled in training
    model_type: logistic regression, randomforest, etc.
    save_dir: where to store model
    '''
    if oversample:
        print(Counter(y_train))
        # define oversampling strategy
        oversample = RandomOverSampler(sampling_strategy='minority')
        # fit and apply the transform
        mat_train_over, y_train_over = oversample.fit_resample(mat_train, y_train)
        # summarize class distribution
        print(Counter(y_train_over))

    else:
        mat_train_over = mat_train
        y_train_over = y_train

    if model_type=="mlp":
        clf = MLPClassifier(random_state=0, hidden_layer_sizes=tuple(hidden_layer_sizes), early_stopping=True)
    elif model_type=="rf":
        clf = RandomForestClassifier(random_state=0, max_depth=max_depth)
    elif model_type=="xgb":
        clf = xgb.XGBClassifier(random_state=0, max_depth=max_depth, scale_pos_weight=2)
    else:
        clf = LogisticRegression(max_iter=1000)
        
    clf.fit(mat_train_over, y_train_over)

    
    pkl.dump(clf, open(save_dir+"model"+model_type+".sav", 'wb'))
    return clf

def test(clf, mat_train, mat_test, mat_val, y_train, y_test, y_val, save_dir):

    dct = {"model": clf}
    ###---------------------------TRAINING-------------------------------
    print('\t\t\t TRAINING SET')
    preds = clf.predict(mat_train)
    probs = clf.predict_proba(mat_train)
    preds = np.array([1 if p>0.5 else 0 for p in probs[:,1]])

    precision, recall, thresholds = precision_recall_curve(y_train, probs[:,1])
    area = auc(recall, precision)
    print('AUC-ROC:: %0.2f' % roc_auc_score(y_train, probs[:,1]))
    print("Area Under PR Curve(AP): %0.2f" % area)  #should be same as AP?
    print('brier score: %0.2f' % brier_score_loss(y_train, probs[:,1]))
    print('F2-score: %0.2f' % fbeta_score(y_train, preds, beta=2))
    print(classification_report(y_train, preds))
    cm = confusion_matrix(y_train, preds, labels = [0, 1])
    print('Confusion Matrix:\n', cm)

    dct["probs_train"] = probs
    dct["labels_train"] = y_train

    ###---------------------------VAL--------------------------------
    print('\t\t\t VAL SET')
    preds = clf.predict(mat_val)
    probs = clf.predict_proba(mat_val)
    preds = np.array([1 if p>0.5 else 0 for p in probs[:,1]])

    precision, recall, thresholds = precision_recall_curve(y_val, probs[:,1])
    area = auc(recall, precision)
    print('AUC-ROC:: %0.2f' % roc_auc_score(y_val, probs[:,1]))
    print("Area Under PR Curve(AP): %0.2f" % area)  #should be same as AP?
    print('brier score: %0.2f' % brier_score_loss(y_val, probs[:,1]))
    print('F2-score: %0.2f' % fbeta_score(y_val, preds, beta=2))
    print(classification_report(y_val, preds))
    cm = confusion_matrix(y_val, preds, labels = [0, 1])
    print('Confusion Matrix:\n', cm)

    dct["probs_val"] = probs
    dct["labels_val"] = y_val
    
    ###---------------------------TEST--------------------------------
    print('\t\t\t TEST SET')
    preds = clf.predict(mat_test)
    probs = clf.predict_proba(mat_test)
    preds = np.array([1 if p>0.5 else 0 for p in probs[:,1]])

    precision, recall, thresholds = precision_recall_curve(y_test, probs[:,1])
    area = auc(recall, precision)
    print('AUC-ROC:: %0.2f' % roc_auc_score(y_test, probs[:,1]))
    print("Area Under PR Curve(AP): %0.2f" % area)  #should be same as AP?
    print('brier score: %0.2f' % brier_score_loss(y_test, probs[:,1]))
    print('F2-score: %0.2f' % fbeta_score(y_test, preds, beta=2))
    print(classification_report(y_test, preds))
    cm = confusion_matrix(y_test, preds, labels = [0, 1])
    print('Confusion Matrix:\n', cm)

    dct["probs_test"] = probs
    dct["labels_test"] = y_test

    
    pkl.dump(dct, open(save_dir+"results.pkl", 'wb'))

    return dct
