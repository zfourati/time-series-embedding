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
#%%

from data_loader import load_data
cases, ntl_data = load_data()


import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def detect_cases(ntl_df, **nw_params):
    """Returns {case_id: DataFrame of detector output} for cases in the given split."""
    nw = NightWatch(**nw_params)
    out = {}
    for case_id, df in ntl_df.groupby('case_id'):
        nw_result = nw.detect(df.set_index('time')['ntl_filled'])
        out[case_id] = nw_result[nw_result.alarm]
    return out


def alarm_pr(outs, cases, before=30, after=30):
    b, a = pd.Timedelta(days=before), pd.Timedelta(days=after)
    n_alarms = alarms_in_window = events_detected = total_events = 0

    for cid, o in outs.items():
        alarms = pd.DatetimeIndex(o.index)
        n_alarms += len(alarms)

        if cases.loc[cid, 'event_type'] == 'peace':
            continue  # all alarms here are FP (already in n_alarms)

        events = pd.to_datetime(cases.loc[cid, 'event_dates'].split(';'))
        total_events += len(events)

        alarm_hit = np.zeros(len(alarms), dtype=bool)
        for t0 in events:
            near = (alarms >= t0 - b) & (alarms <= t0 + a)
            alarm_hit |= near            # alarm is TP if near ANY event
            events_detected += bool(near.any())   # event is detected

        alarms_in_window += int(alarm_hit.sum())

    return {
        'precision': alarms_in_window / n_alarms if n_alarms else np.nan,
        'recall': events_detected / total_events if total_events else np.nan,
        'tp_alarms': alarms_in_window,
        'fp': n_alarms - alarms_in_window,
        'tp_events': events_detected,
        'fn': total_events - events_detected,
    }
#%%
results = []
grid = {
    'score': ["logdrop","chronos-pit"],
    'context_days': [49],
    'alpha': [0.01, 0.02, 0.05, 0.1, 0.2,0.3],
    'warmup': [100],
    'device': [device]
}
rows = []
for vals in itertools.product(*grid.values()):
    prm = dict(zip(grid, vals))
    outs = detect_cases(ntl_data,  **prm)
    pr_rec = alarm_pr(outs, cases, before=30, after=30)
    results.append({'prm' : prm,
                    'precision' : pr_rec['precision'],
                    'recall': pr_rec['recall']})

results_df = pd.DataFrame(results)
results_df = pd.json_normalize(results, sep="_")

# Optional: convert torch.device objects to strings like "cuda"
results_df["prm_device"] = results_df["prm_device"].astype(str)
print(results_df.sort_values('recall', ascending=False))

results_df.to_csv('Nightwatch_results/nightwatch_sensitivity_analysis30.csv', index=False)

df_logdrop = results_df[results_df['prm_score'] == 'logdrop'].copy()
df_chronos = results_df[results_df['prm_score'] == 'chronos-pit'].copy()

fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(20, 8), sharey='row', sharex=True)

sns.lineplot(data=df_logdrop, x='prm_alpha', y='precision', ax=ax[0,0], color='blue', label='Precision')
sns.lineplot(data=df_logdrop, x='prm_alpha', y='recall', ax=ax[1,0], color='red', label='Recall')
sns.scatterplot(data=df_logdrop, x='prm_alpha', y='precision', ax=ax[0,0], color='blue')
sns.scatterplot(data=df_logdrop, x='prm_alpha', y='recall', ax=ax[1,0], color='red')
ax[0,0].set_title('Logdrop ')
ax[1,0].set_xlabel('Alpha')
ax[0,0].set_ylabel('Score')

sns.lineplot(data=df_chronos, x='prm_alpha', y='precision', ax=ax[0,1], color='blue', label='Precision')
sns.lineplot(data=df_chronos, x='prm_alpha', y='recall', ax=ax[1,1], color='red', label='Recall')
sns.scatterplot(data=df_chronos, x='prm_alpha', y='precision', ax=ax[0,1], color='blue')
sns.scatterplot(data=df_chronos, x='prm_alpha', y='recall', ax=ax[1,1], color='red')
ax[0,1].set_title('Chronos')
ax[1,1].set_xlabel('Alpha')
ax[1,0].set_ylabel('Score')

#ax[1].set_xlabel('Alpha')
#ax[1].set_ylabel('Score')

fig.suptitle('Nightwatch: Precision and Recall vs Alpha ', fontsize=16)
fig.savefig('Nightwatch_results/nightwatch_sensitivity_analysis30.png')

#%%
fig, ax = plt.subplots(figsize=(5, 4))

for df, color, name in [(df_logdrop, 'tab:blue', 'Logdrop'),
                        (df_chronos, 'tab:red', 'Chronos-pit')]:
    d = df[df['prm_alpha']!=0.3].dropna(subset=['precision', 'recall']).sort_values('prm_alpha')
    ax.plot( d['recall'],d['precision'], color=color, marker='o', label=name)
    for _, r in d.iterrows():          # optional: label each point with its alpha
        ax.annotate(f"{r['prm_alpha']:g}", ( r['recall'], r['precision']),
                    textcoords='offset points', xytext=(4, 4), fontsize=7, color=color)

ax.set_ylabel('Precision (alarm-level)')
ax.set_xlabel('Recall (event-level)')

ax.set_title('NightWatch: precision vs recall (alpha sweep)')
ax.legend()
plt.tight_layout()
fig.savefig('Nightwatch_results/nightwatch_sensitivity_analysis_precision_recall30.png')

# %%
