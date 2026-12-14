
import torch
import torch._dynamo  # force torch's heavy lazy imports to load before TF/grpc/protobuf
import pandas as pd
import numpy as np
import os
import json
import torch.nn.functional as F
from mantis.architecture import Mantis8M
from mantis.architecture import MantisV2   
from mantis.trainer import MantisTrainer

MANTIS_METHODS = {
    'Mantis-8M':    'mantis',
    'MantisPlus':   'mantis_plus',
    'Mantis-Utica': 'utica',
    'MantisV2':     'mantis_v2'}

CHECKPOINTS = {
    "mantis":      (Mantis8M, "paris-noah/Mantis-8M", None),
    "mantis_plus": (Mantis8M, "paris-noah/MantisPlus", None),
    "utica":       (Mantis8M, "fegounna/Utica", "3cff4f954191b5bf9839b7a41117e2b24e7693ab"),
    "mantis_v2":   (MantisV2, "paris-noah/MantisV2", None)}

class Mantis:
    def __init__(self, mantis_method, d_window, tag , device= 'cpu', target_len=512, classes = {'disaster': 0, 'conflict': 1, 'peace': 2}):
        self.mantis_method = mantis_method
        self.device = device
        self.tag = tag
        self.target_len= target_len
        self.d_window = d_window
        self.classes = classes
        
        cls, ckpt, rev = CHECKPOINTS[MANTIS_METHODS[self.mantis_method]]
        net = cls(device= self.device)
        if ckpt.endswith(".pt"):
            state = torch.load(ckpt, map_location=self.device)
            net.load_state_dict(state)          # if this fails on keys, inspect `state.keys()`
        else:
            net = net.from_pretrained(ckpt, revision=rev) if rev else net.from_pretrained(ckpt)
            
        self.trainer = MantisTrainer(device=self.device, network=net)
        
    
    def to_mantis_input(self, X):
        X = torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1)
        return F.interpolate(X, size=self.target_len, mode="linear", align_corners=False).numpy()
    
    def load_trainer(self,X, y):
        X_512 = self.to_mantis_input(X)
        
        # a few samples per class, just to create the head with the right shape
        idx = np.concatenate([np.where(y == c)[0][:4] for c in np.unique(y)])
        self.trainer.fit(X_512[idx], y[idx], num_epochs=1)   # pass the same other fit args you used originally
                    
        self.trainer.fine_tuned_model.load_state_dict(torch.load(f"{self.tag}_ftmodel_state.pt", map_location=self.device))
        
        self.trainer.fine_tuned_model.eval()
        
        return self.trainer
        
    def finetune_classifier(self, X_train, y_train, X_val,  X_test, y_val = None, y_test=None, save_trainer=True):

        X_train_512 = self.to_mantis_input(X_train)
        X_val_512 = self.to_mantis_input(X_val)
        X_test_512 = self.to_mantis_input(X_test)
        
        self.trainer.fit(X_train_512, y_train)
        
        y_pred_val = self.trainer.predict(X_val_512)
        y_pred_test = self.trainer.predict(X_test_512)
        
        if save_trainer:
            torch.save(self.trainer.fine_tuned_model.state_dict(),
                       f"{self.tag}_ftmodel_state.pt")
            with open(f"{self.tag}_meta.json", "w") as f:
                json.dump({"feature": "event_type", "d_window": self.d_window,
                           "method": self.mantis_method,
                           "fine_tuning_type": self.trainer.fine_tuning_type,
                           "n_classes": int(len(np.unique(y_train))),
                           "target_len": self.target_len,
                           "classes": self.classes}, f)
            print(f'Model saved in {self.tag}')
        return y_pred_val, y_pred_test
        
    def calculate_embedding(self, X):
        X_512 = self.to_mantis_input(X)
        return self.trainer.transform(X_512)
    
            
        
            