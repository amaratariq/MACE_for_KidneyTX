import numpy as np
from torch.utils.data import Dataset
import normalizer
import torch


class ECGDataset(Dataset):
    def __init__(self, df, ecg, length):
        self.df = df
        self.ecg = ecg
        self.targets = self.df.CardiacFuture.values
        self.sig_length = length
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        key = self.df.at[self.df.index[index], 'Image Name']
        idx = list(self.ecg['Image Name'].values()).index(key)
        
        x = self.ecg['Lead1'][idx]
        if type(x) is list:
            x = np.array(x)
        x = x[~np.isnan(x)][:self.sig_length]
        x = normalizer.z_norm(x).reshape(1, -1)
        for j in [2,3,4,5,6]:
            sig = self.ecg['Lead'+str(j)][idx]
            if type(sig) is list:
                sig = np.array(sig)
            sig = sig[~np.isnan(sig)][:self.sig_length]
            sig = normalizer.z_norm(sig).reshape(1, -1)
            x = np.concatenate((x, sig), axis=0)

        y = self.df.at[self.df.index[index], 'CardiacFuture_confirmed']
        x = torch.tensor(x, dtype=torch.float)
        y = torch.tensor(y, dtype=torch.float)
        return x, y #y normalized