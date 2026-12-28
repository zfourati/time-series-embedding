#%%
import pandas as pd
import numpy as np
import os
from data_loader import load_data
 
from datetime import timedelta
from sklearn.preprocessing import StandardScaler

#%%
path = 'data/sliced_data_city'
os.makedirs(path, exist_ok=True)
#%% Load data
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
feature_dict = {'event_type': {'disaster': 0, 'conflict': 1, 'peace': 2},
 'Continent': {'Asia': 0,
  'South America': 1,
  'North America': 2,
  'Oceania': 3,
  'Africa': 4,
  'Europe': 5}}
#%%


def _rescale(frame):
    frame = frame.copy()
    frame['time_step'] = frame.groupby('case_id').cumcount()
    frame['ntl_std'] = StandardScaler().fit_transform(
        frame['ntl_filled'].values.reshape(-1, 1)
        ).ravel()
    return frame

def calculate_sliced_data(ntl_data, cases, d_window):
    case_ids = {}
    frames = []
    meta = []

    for case_id, df in ntl_data.groupby('case_id'):
        n_events = cases.loc[case_id, 'n_events']
        event_dates = pd.to_datetime(cases.loc[case_id, 'event_dates'].split(';')) if n_events > 1 else [cases.loc[case_id, 'event_date']]
        
        max_day_end = df['time_step'].max() - 2 * d_window - 1  # Ensure we have enough data for the last window
        
        for num_windows in range(max_day_end):
            
            window_start =df[df['time_step'] == (df['time_step'].min() + num_windows)].iloc[0]['time']
            window_end = window_start  + timedelta(days=2 * d_window )
            
            df_win = df[(df['time'] >= window_start) & (df['time'] <= window_end)].copy()
            if df_win.empty or df_win.isna().all().all():  # or df_win['ntl'].count() < d_window: # Keep windows with missing data
                continue 
            if len(df_win) < (2 * d_window ) and cases.loc[case_id, 'split_event_type'] == 'train':
                continue
            if any((window_start <= event_date <= window_end) for event_date in event_dates):
                event_type_win = cases.loc[case_id, 'event_type']
            else:
                event_type_win = 'peace'
            
            
            new_case_id = f"{case_id}_{str(window_start).split(' ')[0].replace('-','')}_{event_type_win}"  # window start date is used to identify the window
            
            df_win['case_id'] = new_case_id 
            df_win['original_id'] = case_id
            df_win['original_event'] = cases.loc[case_id, 'event_type']
            
            std_df_win = _rescale(df_win)
            frames.append(std_df_win)
            
            if event_type_win != 'peace':
                event_date = next(event_date for event_date in event_dates if window_start <= event_date <= window_end)
                event_position = std_df_win[std_df_win['time'] == event_date].iloc[0]['time_step']
            else:
                event_date = None
                event_position = None
            
            meta.append({
                        'case_id': new_case_id,
                        'original_id': case_id,
                        'event_type': event_type_win,
                        'original_event': cases.loc[case_id, 'event_type'],
                        'event_date': event_date,
                        'window_start': window_start,
                        'window_end': window_end,
                        'event_position': event_position,
                        'event_type_class': feature_dict['event_type'][event_type_win] if event_type_win in feature_dict['event_type'] else None
                        })
            case_ids[new_case_id] = case_id
            
            
    new_ntl = (pd.concat(frames, ignore_index=True)
                if frames else pd.DataFrame(columns=ntl_data.columns))

    # Build cases_window from `cases` (not a list of Series) so column dtypes
    # (datetime, int *_class labels, ...) are preserved instead of becoming object.
    if meta:
        m = pd.DataFrame(meta).set_index('case_id')
        cases_window = cases.loc[m['original_id']].copy()
        cases_window.index = m.index
        for c in m.columns:
            cases_window[c] = m[c]
    else:
        cases_window = cases.iloc[0:0].copy()
        cases_window['original_id'] = pd.Series(dtype=object)
        
    new_ntl['time'] = pd.to_datetime(new_ntl['time'])
    return case_ids, new_ntl, cases_window
# %%



#%%
from sklearn.model_selection import train_test_split

for d_window in [ 7, 14,30]:
    case_ids, new_ntl, cases_window =calculate_sliced_data(ntl_data, cases, d_window)
    
    cases_window['split_event_type'] = cases_window['original_id'].map(case_split)
    # Equilibrate classes
    for split in ['train', 'test', 'val']:
        keep_peace, remove_peace = train_test_split(
            cases_window[(cases_window['event_type'] == 'peace') & (cases_window['split_event_type'] == split)].index,
            train_size=min(len(cases_window[(cases_window['event_type'] == 'conflict') & (cases_window['split_event_type'] == split)]),len(cases_window[(cases_window['event_type'] == 'disaster') & (cases_window['split_event_type'] == split)])),
            stratify=cases_window[(cases_window['event_type'] == 'peace') & (cases_window['split_event_type'] == split)]['country'],
            random_state=42,
        )
        cases_window.loc[remove_peace, 'split_event_type'] = 'unused'
        
    new_ntl['split_event_type'] = new_ntl['case_id'].map(cases_window['split_event_type'].to_dict())
    
    
    new_ntl.to_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'), index=False)
    cases_window.to_csv(os.path.join(path, f'cases_window_{d_window}d.csv'), index=True)
    
    
    
    
#%%


