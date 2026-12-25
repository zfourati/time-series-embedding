#%%
#%%
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

feature_dict = {'event_type': {'disaster': 0, 'conflict': 1, 'peace': 2},
 'Continent': {'Asia': 0,
  'South America': 1,
  'North America': 2,
  'Oceania': 3,
  'Africa': 4,
  'Europe': 5}}

def _rescale(frame):
    frame = frame.copy()
    frame['time_step'] = frame.groupby('case_id').cumcount()
    frame['ntl_std'] = StandardScaler().fit_transform(
        frame['ntl_filled'].values.reshape(-1, 1)
        ).ravel()
    return frame


def calculate_window(ntl_data, cases, d_window, feature):
    frames = []           
    meta = []

    # plain Python float -> no NumPy "generic unit" timedelta warning
    window = pd.Timedelta(days=float(d_window))


    for case_id, df in ntl_data.groupby('case_id'):
        n_events = cases.loc[case_id, 'n_events']
        event_dates = pd.to_datetime(cases.loc[case_id, 'event_dates'].split(';')) if n_events > 1 else [cases.loc[case_id, 'event_date']]
        event_type = cases.loc[case_id, 'event_type']
        continent = cases.loc[case_id, 'Continent']
        
        for i, event_date in enumerate(event_dates):
            start_date = event_date - window
            end_date = event_date + window
                     
            df_win = df[(df['time'] >= start_date) & (df['time'] <= end_date)].copy()

            if df_win.empty or df_win.isna().all().all():# or df_win['ntl'].count() < d_window: 
                continue
            if df_win['ntl'].count() < d_window  and cases.loc[case_id, f'split_{feature}'] == 'train':
                continue
            
            new_case_id = f"{case_id}_{str(start_date).split(' ')[0].replace('-','')}_{event_type}"  # window start date is used to identify the window
                        
            df_win['case_id'] = new_case_id 
            df_win['original_id'] = case_id
            std_df_win = _rescale(df_win)
            frames.append(std_df_win)
              
            meta.append({
                                    'case_id': new_case_id,
                                    'original_id': case_id,
                                    'event_type': event_type,
                                    'event_date': event_date,
                                    'window_start': start_date,
                                    'window_end': end_date,
                                    'event_type_class': feature_dict['event_type'][event_type] if event_type in feature_dict['event_type'] else None,
                                    'Continent_class': feature_dict['Continent'][continent] if continent in feature_dict['Continent'] else None
                                    })  

    new_ntl = (pd.concat(frames, ignore_index=True)
                if frames else pd.DataFrame(columns=ntl_data.columns))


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
    return cases_window, new_ntl
# %%
