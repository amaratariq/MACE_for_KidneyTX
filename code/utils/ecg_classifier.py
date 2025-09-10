import torch.nn as nn

'''
number of conv layers can be varied. 
deeper model overfitted, so only the first layer was kept
'''

class ECG_Classifier(nn.Module):
    def __init__(self,verbose = False):
        super(ECG_Classifier, self).__init__()
    
        self.conv1 = nn.Conv1d(in_channels=6, out_channels=32, kernel_size=50, padding=25)#'same')
        self.bn1 = nn.BatchNorm1d(num_features=32)
        
#         self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=50, padding=25)#'same')
#         self.bn2 = nn.BatchNorm1d(num_features=64)
        
#         self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=15, padding='same')
#         self.bn3 = nn.BatchNorm1d(num_features=128)

        self.relu = nn.ReLU()
    
        self.drop_50 = nn.Dropout(p=0.5)

        self.maxpool = nn.MaxPool1d(kernel_size=50) 

        self.flat = nn.Flatten()
        
        #shape needs to be differnet based on the design of conv layers
        self.dense1 = nn.Linear(32 * 14, 128)#128 * 149, 512) #149 - 5, 49 - 15, 29 - 25, 14 - 50
        
#         self.dense2 = nn.Linear(512, 256) 
        
        self.dense_final = nn.Linear(128, 1)
        
        self.softmax= nn.LogSoftmax(dim=1)
        
        self.verbose = verbose
    def forward(self, x):
        
        out = self.conv1(x)
        out = self.relu(self.bn1(out))
        if self.verbose:
            print('Conv1:\t', out.shape)

#         out = self.conv2(out)
#         out = self.relu(self.bn2(out))
#         if self.verbose:
#             print('Conv2:\t', out.shape)
#         out = self.conv3(out)
#         out = self.relu(self.bn3(out))
#         if self.verbose:
#             print('Conv3:\t', out.shape)

        out = self.drop_50(out)
        if self.verbose:
            print('Drop:\t', out.shape)
        out = self.maxpool(out)
        if self.verbose:
            print('MaxPool:\t', out.shape)
        out = self.flat(out)
        if self.verbose:
            print('Flat:\t', out.shape)
        out = self.relu(self.dense1(out))
        out = self.drop_50(out)
        if self.verbose:
            print('Dense1:\t', out.shape)

#         out = self.relu(self.dense2(out))
#         out = self.drop_50(out)
#         if self.verbose:
#             print('Dense2:\t', out.shape)

        out = self.dense_final(out)
        if self.verbose:
            print('Dense_final:\t', out.shape)
        
        return out