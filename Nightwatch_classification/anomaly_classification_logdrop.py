#%%
import torch
import torch._dynamo  # force torch's heavy lazy imports to load before TF/grpc/protobuf
import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, ConfusionMatrixDisplay, confusion_matrix
import geopandas as gpd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
from mantis.architecture import Mantis8M
from mantis.architecture import MantisV2   
from mantis.trainer import MantisTrainer
from sklearn.utils.class_weight import compute_class_weight

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from sklearn.preprocessing import StandardScaler

from chronos_bolt_classifier import fit_classifier, predict, save_classifier, load_classifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from mantis_classifier import Mantis

from nightwatch import NightWatch

def _rescale(frame):
    frame = frame.copy()
    frame['time_step'] = frame.groupby('case_id').cumcount()
    frame['ntl_std'] = StandardScaler().fit_transform(
        frame['ntl_filled'].values.reshape(-1, 1)
        ).ravel()
    return frame
#%%
## Load data 

from data_loader import load_data
cases, ntl_data = load_data()

from sklearn.model_selection import train_test_split
train_idx, val_test_idx = train_test_split(
            cases.index,
            train_size=0.5,

            stratify=cases['event_type'],
            random_state=42,
        )

cases['split_event_type'] = 'test'
cases.loc[train_idx, 'split_event_type'] = 'train'

val_idx, test_idx = train_test_split(
            cases.loc[val_test_idx].index,
            train_size=0.5,

            stratify=cases.loc[val_test_idx,'event_type'],
            random_state=42,
        )
cases.loc[val_idx, 'split_event_type'] = 'val'

#%%

embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base']

path_checkpoints = 'ft_checkpoints_Mantis_Chronos_eq'
path = 'data/sliced_data_eq'
result_folder = 'Nightwatch_results_eq'

# Load anomalies detected by Nightwatch
anomaly_results = pd.read_csv(f'{result_folder}/anomaly_results_logdrop.csv')
#%%
for d_window in [7 ]:
    
    # Calculate sliced data for the given window size
    print(f'Processing window size: {d_window} days')
    
    # Create a new DataFrame to hold anomaly cases with additional metadata. 
    cases_anomaly = anomaly_results.rename(columns={'case_id': 'original_id'}).copy()
    cases_anomaly['window_start'] = pd.NaT
    cases_anomaly['window_end'] = pd.NaT
    cases_anomaly['case_id'] = pd.NA
    cases_anomaly['original_event'] = cases_anomaly['original_id'].map(cases['event_type'].to_dict())
    cases_anomaly['city'] = cases_anomaly['original_id'].map(cases['city'].to_dict())
    cases_anomaly['country'] = cases_anomaly['original_id'].map(cases['country'].to_dict())
    cases_anomaly['event_dates'] = cases_anomaly['original_id'].map(cases['event_dates'].to_dict())
    cases_anomaly['sufficient_data'] = True 
    

    frames = []


    for case_id ,df in cases_anomaly.groupby('original_id'):
        classified_times = set() # Not have 2 anomalies in same window
        for i , anomaly_row in df.sort_values('time').iterrows():
            anomaly_date = pd.Timestamp(anomaly_row['time'])
            
            if anomaly_date in classified_times:
                continue

            new_case_id = f"{case_id}_{str(anomaly_row['time']).split(' ')[0].replace('-','')}"
            cases_anomaly.loc[i, 'case_id'] = new_case_id
            cases_anomaly.loc[i,'original_event'] = cases.loc[case_id, 'event_type']
            
            start_date = anomaly_date - pd.Timedelta(days=d_window)
            end_date = anomaly_date + pd.Timedelta(days=d_window)
            
            classified_times.update(pd.date_range(start_date, end_date)) 
                        
            cases_anomaly.loc[i, 'window_start'] = start_date
            cases_anomaly.loc[i, 'window_end'] = end_date
            
            df_win = ntl_data[(ntl_data['case_id'] == case_id) & (ntl_data['time'] >= start_date) & (ntl_data['time'] <= end_date)].rename(columns={'case_id': 'original_id'}).copy()
            df_win['case_id'] = new_case_id

            if df_win.empty or df_win.isna().all().all() or df_win['ntl'].count() < d_window:
                #print(f"Skipping case {case_id} for anomaly at {anomaly_date} due to insufficient data in the window.")
                cases_anomaly.loc[i, 'sufficient_data'] = False
                
                continue
            std_df_win = _rescale(df_win)
            frames.append(std_df_win)
    ntl_anomaly = (pd.concat(frames, ignore_index=True)
                    if frames else pd.DataFrame(columns=ntl_data.columns))
    ntl_anomaly['time'] = pd.to_datetime(ntl_anomaly['time'])
    
    # Save the anomaly cases and their corresponding NTL data to CSV files
    #cases_anomaly.to_csv(os.path.join(result_folder, f'cases_window_{d_window}d_anomalies_logdrop_100.csv'), index=False)
    ntl_anomaly.to_csv(os.path.join(result_folder, f'ntl_data_{d_window}d_anomalies_logdrop.csv'), index=False)
    
    X_test_anomaly = ntl_anomaly.pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    
    # Classify anomalies detected
    ## Load models
    # Need to load the cases_window and ntl_window data for the given d_window to load the models and classify the anomalies detected. 
    cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    ntl_window   = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
    ntl_window['time'] = pd.to_datetime(ntl_window['time'])
    X_train_norm = ntl_window[ntl_window['split_event_type'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_train = cases_window.loc[X_train_norm.index, 'event_type_class'].values
    
    for embed_method in embedding_methods:
        print(f'======== Load model: {embed_method} ============')
    
        tag = f"{path_checkpoints}/event_type_{d_window}_{embed_method}"
        meta = json.load(open(f"{tag}_meta.json"))
        try:
            if 'Mantis' in embed_method:
                #Load model
                mantis = Mantis(embed_method, d_window, tag , device= device, target_len=512, classes = {'disaster': 0, 'conflict': 1, 'peace': 2})
                mantis.load_trainer(X_train_norm, y_train)
                ## Classify using model
                y_pred = mantis.trainer.predict(mantis.to_mantis_input(X_test_anomaly))
                    
                
            else: # Chronos
                chronos_checkpoint = 'amazon/'+ embed_method.lower()
                model = load_classifier(tag,
                                            n_classes=3,
                                            model_id=chronos_checkpoint,   # same base model as training
                                            device=str(device))
                y_pred = predict(model, X_test_anomaly.values, str(device))       
                    
                del model
                
            pred = pd.Series(y_pred, index=X_test_anomaly.index)
            cases_anomaly[f'{embed_method}'] = cases_anomaly['case_id'].map(pred)
                
            torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"Error with embedding method {embed_method}: {e}")
    cases_anomaly.to_csv(os.path.join(result_folder, f'cases_window_{d_window}d_anomalies_logdrop.csv'), index=False)
            
 