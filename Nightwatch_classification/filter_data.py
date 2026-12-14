# Remove windows where the event is at beginning or end

#%%
import pandas as pd
import numpy as np
import os
from data_loader import load_data
 
from datetime import timedelta
from sklearn.preprocessing import StandardScaler

#%%
path = 'data/sliced_data'
new_path_filter = 'data/sliced_data_filter'
new_path_eq = 'data/sliced_data_eq'
os.makedirs(new_path_filter, exist_ok=True)
os.makedirs(new_path_eq, exist_ok=True)
from sklearn.model_selection import train_test_split


from data_loader import load_data
cases, ntl_data = load_data()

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

for d_window in [7,14,30]:
    print(f'{10*'-'} Running window {d_window}')
    new_ntl = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
    cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    
    # Equilibrate classes # all positions of events
    cases_window['split_event_type'] = cases_window['original_id'].map(cases['split_event_type'].to_dict())
    for split in ['train', 'test', 'val']:
        keep_peace, remove_peace = train_test_split(
            cases_window[(cases_window['event_type'] == 'peace') & (cases_window['split_event_type'] == split)].index,
            train_size=min(len(cases_window[(cases_window['event_type'] == 'conflict') & (cases_window['split_event_type'] == split)]),len(cases_window[(cases_window['event_type'] == 'disaster') & (cases_window['split_event_type'] == split)])),
            stratify=cases_window[(cases_window['event_type'] == 'peace') & (cases_window['split_event_type'] == split)]['country'],
            random_state=42,
        )
        cases_window.loc[remove_peace, 'split_event_type'] = 'unused'
        
    new_ntl['split_event_type'] = new_ntl['case_id'].map(cases_window['split_event_type'].to_dict())
    
    new_ntl[new_ntl['split_event_type'] != 'unused'].to_csv(os.path.join(new_path_eq, f'ntl_data_{d_window}d.csv'), index=False)
    cases_window[cases_window['split_event_type'] != 'unused'].to_csv(os.path.join(new_path_eq, f'cases_window_{d_window}d.csv'), index=True)
    
    
    min_days = round((d_window * 2 ) * 0.25)
    max_days = round((d_window * 2  ) * 0.75)
    cases_window.loc[(~cases_window['event_position'].isin(range(min_days, max_days + 1))) & (cases_window['event_position'].notna()), 'split_event_type'] = 'unused'
    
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
    
    
    new_ntl[new_ntl['split_event_type'] != 'unused'].to_csv(os.path.join(new_path_filter, f'ntl_data_{d_window}d.csv'), index=False)
    cases_window[cases_window['split_event_type'] != 'unused'].to_csv(os.path.join(new_path_filter, f'cases_window_{d_window}d.csv'), index=True)

#%%