# Remove windows where the event is at beginning or end

#%%
import pandas as pd
import numpy as np
import os
from data_loader import load_data
 
from datetime import timedelta
from sklearn.preprocessing import StandardScaler

#%%
path = 'data/sliced_data_city'
new_path_filter = 'data/sliced_data_city_filter'

os.makedirs(new_path_filter, exist_ok=True)

from sklearn.model_selection import train_test_split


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

for d_window in [7,14,30]:
    print(f'{10*'-'} Running window {d_window}')
    new_ntl = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
    cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    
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