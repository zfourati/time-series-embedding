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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, ConfusionMatrixDisplay, confusion_matrix

import itertools
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import torch

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%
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

classes_dict = {'disaster': 0, 'conflict': 1, 'peace': 2}

def evaluate_results_alarm(cases_anomaly_df, total_events, method):
    """
    Evaluate one classifier on the anomalies of one Nightwatch model and window size.

    Only anomalies with both a true label and a prediction are evaluated, so
    suppressed anomalies and those without a prediction are excluded.
    Labels: 0 = disaster, 1 = conflict, 2 = peace. "Event" = disaster or conflict.

    Parameters
    ----------
    cases_anomaly_df : pandas.DataFrame
        One row per anomaly, with 'event_type' (true label), 'detected_event_id'
        (';'-separated IDs) and one prediction column per classifier.
    total_events : int
        Number of unique annotated events in the test set.
    method : str
        Name of the classifier's prediction column.

    Returns
    -------
    dict
        Counts (per anomaly window)
            tp_alarm : windows containing an annotated event.
            fp_alarm : windows containing no annotated event.
            tp_event : true alarms predicted as an event (type may be wrong).
            fp_event : peace windows predicted as an event. 
            tp_disaster, tp_conflict : correctly classified windows per type.

        Classification metrics
            accuracy : 3-class accuracy.
            precision, recall, f1 : 3-class, macro-averaged.
            accuracy_event : event vs. peace accuracy.
            precision_event_macro, recall_event_macro, f1_event : event vs. peace,
                macro-averaged over both classes.

        Alarm filtering
            alarm_precision : share of alarms that are true (Nightwatch alone).
            precision_event : share of predicted events that are true.
            recall_event : share of true alarms kept by the classifier.

        Event coverage (each annotated event counted once)
            nbr_unique_events_detected_alarm : events in any evaluated window.
            nbr_unique_events_kept : events in a window predicted as an event.
            nbr_unique_events_detected_accurately : events in a window with the
                correct type.
            ratio_unique_events_detected_alarm, ratio_events_kept,
            ratio_unique_events_detected_accurately : the three counts above
                divided by total_events.

    Notes
    -----
    recall_event_macro and recall_event only consider Nightwatch's alarms, so missed
    events do not lower them. For end-to-end recall use ratio_events_kept, or
    ratio_unique_events_detected_accurately if the type must also be correct.
    """
    labels = list(classes_dict.values())   # [0, 1, 2]
    names = list(classes_dict.keys())      # disaster, conflict, peace
    peace = classes_dict['peace']

    # Only kept anomalies that have a prediction
    df = cases_anomaly_df[
        cases_anomaly_df['event_type'].notna() & cases_anomaly_df[method].notna()
    ].copy()

    y_true = df['event_type'].astype(int).values
    y_pred = df[method].astype(int).values

    # 3-class metrics (macro)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    # Event vs. peace
    is_true = y_true != peace
    is_pred = y_pred != peace

    # Macro average over both classes (event, peace)
    precision_event_macro, recall_event_macro, f1_event, _ = precision_recall_fscore_support(
        is_true, is_pred, labels=[True, False], average='macro', zero_division=0)
    accuracy_event = accuracy_score(is_true, is_pred)

    # Nightwatch alone
    tp_alarm = int(is_true.sum())
    fp_alarm = int((~is_true).sum())
    alarm_precision = tp_alarm / len(df) if len(df) else 0

    # After the classifier (event class only)
    tp_event = int((is_true & is_pred).sum())
    fp_event = int((~is_true & is_pred).sum())
    precision_event = tp_event / (tp_event + fp_event) if tp_event + fp_event else 0
    recall_event = tp_event / tp_alarm if tp_alarm else 0   # share of true alarms kept

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    counts = pd.Series(np.diag(cm), index=names)

    # Unique annotated events covered by a set of rows
    def n_events(mask):
        ids = (df.loc[mask, 'detected_event_id']
               .dropna()
               .astype(str)
               .str.split(';')
               .explode()
               .str.strip())
        return ids[ids != ''].nunique()

    events_alarm = n_events(np.ones(len(df), dtype=bool))  # found by Nightwatch
    events_kept = n_events(is_pred)                        # kept as either event type
    events_correct = n_events(y_pred == y_true)            # correct event type

    def ratio(n):
        return n / total_events if total_events else 0

    return {
        'tp_alarm': tp_alarm, 'fp_alarm': fp_alarm,
        'tp_conflict': int(counts['conflict']), 'tp_disaster': int(counts['disaster']),
        'tp_event': tp_event,
        'fp_event': fp_event,   
        'accuracy': accuracy, 'recall': recall, 'precision': precision, 'f1': f1,
        'accuracy_event': accuracy_event, 'recall_event_macro': recall_event_macro,
        'precision_event_macro': precision_event_macro, 'f1_event': f1_event,
        'alarm_precision': alarm_precision,
        'precision_event': precision_event,
        'recall_event': recall_event,
        'nbr_unique_events_detected_alarm': events_alarm,
        'nbr_unique_events_kept': events_kept,
        'nbr_unique_events_detected_accurately': events_correct,
        'ratio_unique_events_detected_alarm': ratio(events_alarm),
        'ratio_events_kept': ratio(events_kept),
        'ratio_unique_events_detected_accurately': ratio(events_correct),
    }


#%%

classification_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base']


def compare_results(windows, nw_methods,nightwatch_folder, cases_df, classification_methods = ['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base']):
    results = []
    test = cases_df[cases_df['split_event_type'] == 'test']

    total_events = len({
        f"{cid}_{pd.Timestamp(d.strip()):%Y%m%d}"
        for cid, row in test[test['event_type'] != 'peace'].iterrows()
        for d in str(row['event_dates']).split(';')
    })

      
    for d_window in windows:
        for nw_m in nw_methods:
            cases_anomaly = pd.read_csv(f'{nightwatch_folder}/cases_window_{d_window}d_anomalies_{nw_m}.csv')
            cases_anomaly = cases_anomaly[cases_anomaly['original_id'].isin(test.index)]
            
            for method in classification_methods:
                try:
                    d = {'Nightwatch_method': nw_m, 'window': d_window, 'classification_method': method}
                    d.update(evaluate_results_alarm(cases_anomaly, total_events,  method))
                    results.append(d)
                except Exception as e:
                    print(f"Error with embedding method {method}: {e}")
                     
    return pd.DataFrame(results)


            
#%%

def plot_example(cid, d_window,nightwatch_folder, nw_m, method, ax):
    class_names = {0: 'disaster', 1: 'conflict', 2: 'peace', 'missing': 'no prediction'}
    colors = {0: 'mediumseagreen', 1: 'tomato', 2: 'deeppink', 'missing': 'lightgrey'}
    
    anomaly_df = pd.read_csv(f'{nightwatch_folder}/cases_window_{d_window}d_anomalies_{nw_m}.csv')
    case = cases.loc[cid]
    df_case = ntl_data[ntl_data['case_id'] == cid]
    anoms = anomaly_df[anomaly_df['original_id'] == cid]

    # NTL series
    ax.plot(df_case['time'], df_case['ntl_filled'], color='grey', lw=0.8, ls='--')
    ax.plot(df_case['time'], df_case['ntl'], color='black', lw=1.2)

    # Predicted-class windows (shaded) and detected anomalies (dotted lines)
    for _, row in anoms.iterrows():
        ax.axvline(pd.Timestamp(row['time']), color='royalblue', lw=1.5, ls=':')

        if pd.isna(row['window_start']) or pd.isna(row['window_end']):
            continue  # suppressed anomaly: no window

        pred = row[method]
        color = colors['missing'] if pd.isna(pred) else colors.get(pred, colors['missing'])
        ax.axvspan(pd.Timestamp(row['window_start']), pd.Timestamp(row['window_end']),
                color=color, alpha=0.25, lw=0)

    # Real event(s)
    if case['event_type'] != 'peace':
        if case['n_events'] == 1:
            event_dates = [pd.Timestamp(case['event_date'])]
        else:
            event_dates = pd.to_datetime(case['event_dates'].split(';'))
        for ed in event_dates:
            ax.axvline(ed, color='red', lw=2)

    # Legend: only show classes that actually appear in this plot
    preds_here = set(anoms[method].dropna().astype(int))
    if anoms[method].isna().any():
        preds_here.add('missing')

    """
    handles = [Patch(color=colors[k], alpha=0.4, label=f'Predicted: {class_names[k]}')
            for k in colors if k in preds_here]
    handles += [
        Line2D([0], [0], color='red', lw=2, label=f"Real event: {case['event_type']}"),
        Line2D([0], [0], color='royalblue', lw=1.5, ls=':', label='Detected anomaly'),
        Line2D([0], [0], color='black', lw=1.2, label='NTL'),
        Line2D([0], [0], color='grey', lw=0.8, ls='--', label='NTL filled'),
    ]
    
    fig.legend(handles=handles, loc='outside lower center', ncols=len(handles), frameon=False)
    """
    # Axes styling
    ax.set_xlabel('Time')
    ax.set_ylabel('NTL radiance')
    ax.set_title(f"{cid}: {case['city']}, {case['country']} ({case['event_type']})\n (window size = {d_window}, Nightwatch method = {nw_m}, classification method = {method})",
                fontsize=10, loc='left')
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.margins(x=0.01)
    sns.despine(ax=ax)


#%%
for nw_folder in ['Nightwatch_results_city']:#['Nightwatch_results_filter', 'Nightwatch_results_eq']:
    results = compare_results([7,14,30], ['logdrop', 'chronos'],nw_folder,cases)
    results.to_csv(os.path.join(nw_folder,'results_evaluation_metrics.csv'), index=False)

# %%
