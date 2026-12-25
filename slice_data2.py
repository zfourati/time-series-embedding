#%%
import pandas as pd
import numpy as np
import os
from data_loader2 import load_data
from windowing import calculate_window
 
from datetime import timedelta
from sklearn.preprocessing import StandardScaler

#%%
path = 'data/sliced_data_filter_missing_corrected'
os.makedirs(path, exist_ok=True)
#%% Load data
cases, ntl_data = load_data()

# Standerdize data over original case_id
ntl_data['ntl_std'] = (ntl_data.groupby('case_id')['ntl_filled']
                       .transform(lambda s: StandardScaler().fit_transform(s.to_frame()).ravel()))

#%%

"""
def _rescale(frame):
    frame = frame.copy()
    frame['time_step'] = frame.groupby('case_id').cumcount()
    frame['ntl_std'] = StandardScaler().fit_transform(
        frame['ntl_filled'].values.reshape(-1, 1)
        ).ravel()
    return frame
"""
#%%
def baseline_scale(df_city, window_start, x, n_ref=90, min_obs=30):
    ref = df_city.loc[(df_city['time'] < window_start) &
                      (df_city['time'] >= window_start - timedelta(days=n_ref)), 'ntl'].dropna()
    if len(ref) < min_obs:
        return None
    med = ref.median()
    mad = 1.4826 * (ref - med).abs().median()
    return (x - med) / max(mad, 0.05 * abs(med) + 1e-6)
#%%
def calculate_sliced_data(ntl_data, cases, d_window, POST_BUFFER ):
    

    case_ids = {}
    frames = []
    meta = []

    for case_id, df in ntl_data.groupby('case_id'):
        n_events = cases.loc[case_id, 'n_events']
        event_dates = pd.to_datetime(cases.loc[case_id, 'event_dates'].split(';')) if n_events > 1 else [cases.loc[case_id, 'event_date']]
        
        max_day_end = df['time_step'].max() - 2 * d_window - 1  # Ensure we have enough data for the last window
        case_type = cases.loc[case_id, 'event_type']      # conflict / disaster / peace


        for num_windows in range(max_day_end):
            
            window_start =df[df['time_step'] == (df['time_step'].min() + num_windows)].iloc[0]['time']
            window_end = window_start  + timedelta(days=2 * d_window )
            
            df_win = df[(df['time'] >= window_start) & (df['time'] <= window_end)].copy()
            
            if len(df_win) != 2 * d_window + 1 or df_win['ntl'].count() < d_window:
                continue
            
            ev = pd.DatetimeIndex(event_dates)
            in_win = ev[(ev >= window_start) & (ev <= window_end)]
            before = ev[ev < window_start]
            days_since = (window_start - before.max()).days if len(before) else np.nan
            
            if case_type == 'peace':
                label, phase = 'peace', 'none'
            elif len(in_win):
                label, phase = case_type, 'event'
            elif days_since <= POST_BUFFER:                   # aftermath of a real event
                label, phase = 'aftermath', 'post'
            else:
                label, phase = 'peace', ('pre' if len(before) == 0 else 'between')

            if label in ('conflict', 'disaster'):
                pos = (in_win[0] - window_start).days                 # 0 .. 2*d_window
                days_after = 2 * d_window - pos                       # post-event days inside the window
            else:
                pos = days_after = None
            
            new_case_id = f"{case_id}_{num_windows}_{label}"
            
            df_win['original_id'] = case_id
            df_win['case_id'] = new_case_id 
            
            df_win = df_win.drop(columns= 'time_step').reset_index().reset_index().rename(columns={'level_0': 'time_step'}).drop(columns= 'index')
            frames.append(df_win)
            
            
            meta.append({
                'case_id': new_case_id, 'original_id': case_id,
                'original_event': case_type, 'event_type': label, 'phase': phase,
                'event_date': in_win[0] if len(in_win) else None,
                'event_position': pos, 'days_after_event': days_after,
                'days_since_last_event': days_since,
                'frac_observed': df_win['ntl'].count() / len(df_win),
                'window_start': window_start, 'window_end': window_end,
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

for d_window in [7, 14, 30]:
    POST_BUFFER = 2 * d_window   # minimum; try longer, e.g. 60-90 days
    case_ids, new_ntl, cases_window =calculate_sliced_data(ntl_data, cases, d_window, POST_BUFFER)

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
