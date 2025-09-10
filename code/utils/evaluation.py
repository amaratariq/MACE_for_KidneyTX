import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from sklearn.metrics import  classification_report
import numpy as np
import torch.optim as optim
import utililty_functions

def T_scaling(logits, temperature):
    return torch.div(logits, temperature)

def calibrate(model, graph, features, labels, nid, loss_fn):
    model.eval()
    temperature = nn.Parameter(torch.ones(1))#.cuda())

    # Removing strong_wolfe line search results in jump after 50 epochs
    optimizer = optim.LBFGS([temperature], lr=0.001, max_iter=10000, line_search_fn='strong_wolfe')

    losses = []
    temps = []
    with torch.no_grad():
        logits = model(graph, features)
        if logits.shape[-1] == 1:
            logits = logits.view(-1)
        logits = logits[nid]
        labels = labels[nid]
        loss = loss_fn(logits, labels)

    def _eval():
        loss = loss_fn(T_scaling(logits, temperature), labels)
        loss.backward()
        temps.append(temperature.item())
        losses.append(loss)
        return loss

    optimizer.step(_eval)

    return temperature


def evaluate(model, graph, features, labels, nid, loss_fn, best_thresh=0.5,
            save_file=None, thresh_search=False, temperature=None, print_report=False):
    model.eval()
    with torch.no_grad():
        logits = model(graph, features)
        logits = logits[nid]
        if temperature is not None:
            print("Before temperature scaling logits:", logits)
            logits = T_scaling(logits, temperature)
            print("After temperature scaling logits:", logits)

        if logits.shape[-1] == 1:
            logits = logits.view(-1)  # (batch_size,)

        labels = labels[nid]
        loss = loss_fn(logits, labels)

        if isinstance(loss_fn, nn.BCEWithLogitsLoss):
            logits = logits.view(-1)  # (batch_size,)
            probs = torch.sigmoid(logits).cpu().numpy()  # (batch_size, )
            preds = (probs >= best_thresh).astype(int)  # (batch_size, )
        else:
            # (batch_size, num_classes)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1).reshape(-1)  # (batch_size,)
            probs = np.max(probs, axis=1).reshape(-1)
        print('PREDICTED:\t\tZeros:\t', len([p for p in preds if p==0]), 'Ones:\t', len([p for p in preds if p==1]))
        print('GROUNDTRUTH:\t\tZeros:\t', len([p for p in labels if p==0]), 'Ones:\t', len([p for p in labels if p==1]))
        eval_results = utililty_functions.eval_dict(y=labels.data.cpu().numpy(), 
                                    y_pred=preds, 
                                    y_prob=probs, 
                                    average='macro',
                                    thresh_search=thresh_search,
                                    best_thresh=best_thresh)
        eval_results["loss"] = loss.item()
        if print_report:
            print(classification_report(labels.data.cpu().numpy(), preds))
    if save_file is not None:
        with open(save_file, "wb") as pf:
            pickle.dump({"probs": probs, "labels": labels, "preds": preds}, pf)
    
    return eval_results