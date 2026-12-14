import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from nightwatch import NightWatch

import itertools
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%
from anomaly_detection import anomaly_detection
from anomaly_classification import anomaly_classification

#%%
# WORK FOLDERS AND PARAMETERS
run_anomaly_detection = True
path_checkpoints = 'ft_checkpoints_Mantis_Chronos_city'
sliced_data_path = 'data/sliced_data_city'
nightwatch_folder = 'Nightwatch_results_city'

os.makedirs(path_checkpoints, exist_ok=True)
os.makedirs(sliced_data_path, exist_ok=True)
os.makedirs(nightwatch_folder, exist_ok=True)

nightwatch_methods = ['logdrop','chronos']
#nightwatch_methods = ['chronos']
nightwatch_alpha = [0.05, 0.2]
windows = [7,14,30]
embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base']

#%%
# LOAD DATA
from data_loader import load_data
cases, ntl_data = load_data()
from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
folds = [te for _, te in sgkf.split(cases, cases['event_type'], cases['city'])]
case_split = pd.Series('train', index=cases.index)
case_split.iloc[folds[0]] = 'test'
case_split.iloc[folds[1]] = 'val'

cases['split_event_type'] = cases.index.map(case_split)
ntl_data = ntl_data.merge(
        cases[['split_event_type']].reset_index(inplace=False),

        on='case_id',
        how='left')
#%%
# RUN ANOMALY DETECTION
if run_anomaly_detection:
    for i, nw_method in enumerate(nightwatch_methods):
        print(f'{5*'='} Anomaly detection using {nw_method} (alpha = {nightwatch_alpha[i]}) {5*'='}')
        try:
            anomaly_detection(nightwatch_folder, nw_method,ntl_data, alpha=nightwatch_alpha[i])
        
        except Exception as e:
            print(f"Error with Nightwatch anomaly detection for method= {nw_method} and alpha= {nightwatch_alpha[i]}: {e}")
#%%
# RUN ANOMALY CLASSIFICATION
for nw_method in nightwatch_methods:
    for d_window in windows:
        try:
            anomaly_classification(d_window, cases, ntl_data, sliced_data_path, nw_method, nightwatch_folder,path_checkpoints,device=device, embedding_methods = embedding_methods )
        except Exception as e:
            print(f"Error with Nightwatch anomaly classification for method= {nw_method} and window= {d_window} days: {e}")