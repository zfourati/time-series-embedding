#%%
import pandas as pd
import numpy as np
import os
from data_loader import load_data
from windowing import calculate_window
 
from datetime import timedelta
from sklearn.preprocessing import StandardScaler

#%%
path = 'data/sliced_data_filter_missing'
os.makedirs(path, exist_ok=True)
#%% Load data
cases, ntl_data = load_data()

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
            if df_win.empty or df_win.isna().all().all() or df_win['ntl'].count() < d_window:
                continue
            if len(df_win) < (2 * d_window ):
                continue
            if any((window_start <= event_date <= window_end) for event_date in event_dates):
                event_type_win = cases.loc[case_id, 'event_type']
            else:
                event_type_win = 'peace'
            
            new_case_id = f"{case_id}_{num_windows}_{event_type_win}"
            
            df_win['case_id'] = new_case_id 
            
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
                        'event_date': event_date,
                        'window_start': window_start,
                        'window_end': window_end,
                        'event_position': event_position,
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
        
    return case_ids, new_ntl, cases_window
# %%

for d_window in [ 14, 30]:
    case_ids, new_ntl, cases_window =calculate_sliced_data(ntl_data, cases, d_window)
    #counter = 0
    """
    case_ids_no_var = []
    for case_id, df in new_ntl.groupby('case_id'):
        if cases_window.loc[case_id,'event_type'] == 'peace':
            std = df['ntl_std'].std()
            if std == 0:
                counter += 1
                case_ids_no_var.append(case_id)
    """
    #print(f"For d_window={d_window}, {counter} cases have 0 variance in ntl_std.")
    new_ntl.to_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'), index=False)
    cases_window.to_csv(os.path.join(path, f'cases_window_{d_window}d.csv'), index=True)
    
    
#%%
# Check for cases with 0 variance in ntl_std 
"""
for d_window in [7, 14, 30]:
    cases = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv'))

    ntl = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))

    counter = 0

    case_ids_no_var = []
    for case_id, df in ntl.groupby('case_id'):
        if cases[cases['case_id'] == case_id]['event_type'].iloc[0] == 'peace':
            std = df['ntl_std'].std()
            if std == 0:
                counter += 1
                case_ids_no_var.append(case_id)
                #print(f"Case {case_id} has 0 variance in ntl_std.")
                
    print(f"For d_window={d_window}, {counter} cases have 0 variance in ntl_std.")
    ntl_new = ntl[~ntl['case_id'].isin(case_ids_no_var)]
    cases_new = cases[~cases['case_id'].isin(case_ids_no_var)]
    
    print(f"After removing cases with 0 variance, {len(ntl_new)} / {len(ntl)} rows remain in ntl_data and {len(cases_new)} / {len(cases)} rows remain in cases_window.")
    ntl_new.to_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'), index=False)
    cases_new.to_csv(os.path.join(path, f'cases_window_{d_window}d.csv'), index=False)
    """
# %%
