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

from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = [te for _, te in sgkf.split(cases, cases['event_type'], cases['country'])]
case_split = pd.Series('train', index=cases.index)
case_split.iloc[folds[0]] = 'test'
case_split.iloc[folds[1]] = 'val'

cases['split_event_type'] = cases.index.map(case_split)
ntl_data = ntl_data.merge(
        cases[['split_event_type']].reset_index(inplace=False),

        on='case_id',
        how='left')


#%%
# Load anomalies detected by Nightwatch
anomaly_results = pd.read_csv('Nightwatch_results/anomaly_results_logdrop_100.csv')

#%%

#embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base']
embedding_methods =[ 'MantisV2']
path_checkpoints = 'ft_checkpoints_Mantis_Chronos_2511'
path = 'data/sliced_data_filter_missing_split'
result_folder = 'Nightwatch_results'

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


    for i , anomly_row in anomaly_results.iterrows():
        anomaly_date = pd.Timestamp(anomly_row['time'])
        case_id = anomly_row['case_id']
        new_case_id = f"{anomly_row['case_id']}_{str(anomly_row['time']).split(' ')[0].replace('-','')}"
        cases_anomaly.loc[i, 'case_id'] = new_case_id
        cases_anomaly.loc[i,'original_event'] = cases.loc[case_id, 'event_type']
        
        start_date = anomaly_date - pd.Timedelta(days=d_window)
        end_date = anomaly_date + pd.Timedelta(days=d_window)
                    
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
    ntl_anomaly.to_csv(os.path.join(result_folder, f'ntl_data_{d_window}d_anomalies_logdrop_100.csv'), index=False)
    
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
            cases_anomaly[f'{embed_method}_prediction'] = cases_anomaly['case_id'].map(pred)
                
            torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"Error with embedding method {embed_method}: {e}")
    cases_anomaly.to_csv(os.path.join(result_folder, f'cases_window_{d_window}d_anomalies_logdrop_100.csv'), index=False)
            
 
print(f'{len(cases_anomaly[cases_anomaly['original_event'] == 'peace'])} anomalies detected in {len(cases_anomaly[cases_anomaly['original_event'] == 'peace']['original_id'].unique())}')
print(f'Number of these anomalies without enough data: {len(cases_anomaly[(cases_anomaly['original_event'] == 'peace') & (~cases_anomaly['sufficient_data'])])}')
print(f'Number of these anomalies classified as peace : {len(cases_anomaly[(cases_anomaly['original_event'] == 'peace') & (cases_anomaly['MantisV2_prediction'] == 2)])}')
print(f'Number of these anomalies classified as event : {len(cases_anomaly[(cases_anomaly['original_event'] == 'peace') & (cases_anomaly['MantisV2_prediction'] != 2)])}')

    #%%
    
    
    
    
    

    # we want to classify the anomalies detected so i should look for the windows that contain the anomaly and their classfication and then save the results in a file
    
"""
    
    # Load window data which was already split
    cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    ntl_window   = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
    ntl_window['time'] = pd.to_datetime(ntl_window['time'])
    X_train_norm = ntl_window[ntl_window[f'split_{feature}'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_train = cases_window.loc[X_train_norm.index, feature + '_class'].values
    

    # Create df with only test cases to save as file
    cases_window_test = (cases_window[cases_window['split_event_type'] == 'test']
                     .drop(columns=['split_event_type']).copy())
    
    # Anomaly detection
    anomalies_df = pd.DataFrame(columns=['time','score', 'pvalue', 'alarm', 'original_id'])
    cases_window_test['anomaly_detected'] = pd.NaT
    cases_window_test['anomaly_score'] = np.nan
    cases_window_test['anomaly_pvalue'] = np.nan
    #ntl_test_anomaly = pd.DataFrame(columns= ntl_window.columns)
    for case_id, df in ntl_data[ntl_data['split_event_type'] == 'test'].groupby('case_id'):
        ntl = df.set_index('time')['ntl_filled']
        out = nw.detect(ntl)        # ntl : pd.Series de la moyenne journalière, index = dates, NaN = non observé
        out['original_id'] = case_id
        anomalies_df = pd.concat([anomalies_df, out[out.alarm].reset_index()], ignore_index=True)
        ## Find windows with the anomaly
        for window_id , df_window in ntl_window[ntl_window['original_id'] == case_id].groupby('case_id'):
            for anomaly in out[out.alarm].index:
                if anomaly in df_window['time'].unique():
                    #ntl_test_anomaly = pd.concat([ntl_test_anomaly, df_window], ignore_index=True)
                    cases_window_test.loc[window_id, 'anomaly_detected'] = anomaly
                    cases_window_test.loc[window_id, 'anomaly_score'] = out.loc[anomaly,'score']
                    cases_window_test.loc[window_id, 'anomaly_pvalue'] = out.loc[anomaly,'pvalue']
            
    X_test_anomaly = ntl_window[ntl_window[f'split_{feature}'] == 'test'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_test_anomaly = cases_window_test[ feature + '_class'].values
        
    
    
    # Classify anomalies detected
    ## Load models
    for embed_method in embedding_methods:
        print(f'======== Load model: {embed_method} ============')

        tag = f"{path_checkpoints}/{feature}_{d_window}_{embed_method}"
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
                                            n_classes=len(feature_dict[feature]),
                                            model_id=chronos_checkpoint,   # same base model as training
                                            device=str(device))
                y_pred = predict(model, X_test_anomaly.values, str(device))       
                
                del model
            
            cases_window_test[f'{embed_method}_prediction'] = y_pred
            
            torch.cuda.empty_cache()
                
        except Exception as e:
                print(f"Error with embedding method {embed_method}: {e}")
        
    # Save results
    result_name = f'cases_window_{d_window}d_anomalies.csv'
    cases_window_test.to_csv(os.path.join(result_folder, result_name))
    
        """
#%%
