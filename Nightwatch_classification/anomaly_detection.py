#%%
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



version_name = '_city_filter'
result_path = 'Nightwatch_results' + version_name
os.makedirs(result_path, exist_ok=True)
 
#%%
def anomaly_detection(result_folder, method,ntl_df, filename=None, period=7, context_days=49, alpha=0.05, refractory=10, warmup=100, device=device, batch=256):
    
    if filename == None:
        filename = method
    if method == 'chronos':
        method = "chronos-pit"
        
    nw = NightWatch( score=method,  alpha= alpha, device=device, period=period, context_days=context_days, refractory=refractory, warmup=warmup, batch=batch)
    anomaly_results = pd.DataFrame()
    for case_id, df in ntl_df[ntl_df['split_event_type'] == 'test'].groupby('case_id'):
        nw_result = nw.detect(df.set_index('time')['ntl_filled'])
        out = nw_result[nw_result.alarm].reset_index('time', inplace=False)
        out['case_id'] = case_id
        anomaly_results = pd.concat([anomaly_results, out], ignore_index=True)
        
    print(anomaly_results.head())

    anomaly_results.to_csv(f'{result_folder}/anomaly_results_{filename}.csv', index=False)  
    print(f'Anomalies saved in : {result_folder}/anomaly_results_{filename}.csv')  
    
    return anomaly_results

#%%
"""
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
# Anomaly detection with logdrop
print(f'{5*'='} Anomaly detection using logdrop (alpha = 0.05) {5*'='}')
anomaly_detection(result_path, 'logdrop',ntl_data, alpha=0.05)
#%%
# Anomaly detection with chronos
print(f'{5*'='} Anomaly detection using Chronos (alpha = 0.2) {5*'='}')
anomaly_detection(result_path, 'chronos',ntl_data, alpha=0.2)
"""