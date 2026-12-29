"""Plots for the table returned by compare_results().

"""
#%%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import warnings
import torch
from mantis_classifier import Mantis
import json
import os
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    ConfusionMatrixDisplay, confusion_matrix,
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore", category=DeprecationWarning)

CLASS_NAMES = ['disaster', 'conflict', 'peace']   # codes 0, 1, 2
MARKERS = ['o', 's', '^', 'D']

#%%

def plot_overview(results):
    """Event precision vs. share of events kept, one panel per window.
    Black hollow markers are Nightwatch without a classifier."""
    windows = sorted(results['window'].unique())
    nw_methods = list(results['Nightwatch_method'].unique())
    classifiers = list(results['classification_method'].unique())
    colors = dict(zip(classifiers, plt.cm.tab10.colors))
    markers = dict(zip(nw_methods, MARKERS))

    fig, axes = plt.subplots(1, len(windows), figsize=(5 * len(windows), 5),
                             sharex=True, sharey=True, squeeze=False,
                             layout='constrained')
    for ax, window in zip(axes[0], windows):
        sub = results[results['window'] == window]
        for _, r in sub.iterrows():
            ax.scatter(r['ratio_events_kept'], r['precision_event'], s=70, alpha=0.8,
                       color=colors[r['classification_method']],
                       marker=markers[r['Nightwatch_method']])
        for nw, group in sub.groupby('Nightwatch_method'):
            base = group.iloc[0]
            ax.scatter(base['ratio_unique_events_detected_alarm'], base['alarm_precision'],
                       s=120, facecolors='none', edgecolors='black', linewidths=1.8,
                       marker=markers[nw])
        ax.set_title(f'Window ±{window} days')
        ax.set_xlabel('Share of annotated events kept')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Precision of event alarms')

    handles = [Line2D([], [], marker='o', ls='', color=colors[c], label=c) for c in classifiers]
    handles += [Line2D([], [], marker=markers[n], ls='', color='grey', label=n) for n in nw_methods]
    handles += [Line2D([], [], marker='o', ls='', markerfacecolor='none',
                       color='black', label='Nightwatch only')]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, frameon=False)
    fig.suptitle('Effect of the classifier on Nightwatch alarm precision and event recall',
             fontsize=14)
    return fig

#%%
def plot_heatmaps(results, metric='f1_event'):
    """Classifier x window heatmap, one panel per Nightwatch model."""
    nw_methods = list(results['Nightwatch_method'].unique())
    vmin, vmax = results[metric].min(), results[metric].max()

    fig, axes = plt.subplots(1, len(nw_methods), figsize=(6 * len(nw_methods), 4.5),
                             squeeze=False, layout='constrained')
    for ax, nw in zip(axes[0], nw_methods):
        table = results[results['Nightwatch_method'] == nw].pivot(
            index='classification_method', columns='window', values=metric)
        im = ax.imshow(table.values, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_xticks(range(table.shape[1]), table.columns)
        ax.set_yticks(range(table.shape[0]), table.index)
        ax.set_xlabel('Window (days)')
        ax.set_title(nw)
        for (i, j), value in np.ndenumerate(table.values):
            if not np.isnan(value):
                dark = value < (vmin + vmax) / 2
                ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                        color='white' if dark else 'black')
    fig.colorbar(im, ax=axes[0].tolist(), label=metric)
    return fig

#%%
def plot_funnel(results, top_n=3, rank_by='f1_event', configs=None):
    """Share of annotated events surviving each stage.
    configs: optional list of (nw_method, window, classifier) chosen on validation."""
    keys = ['Nightwatch_method', 'window', 'classification_method']
    if configs is None:
        chosen = results.nlargest(top_n, rank_by)
    else:
        chosen = results.set_index(keys).loc[configs].reset_index()

    stages = ['All events', 'Detected by\nNightwatch', 'Kept as\nevent', 'Correct\ntype']
    columns = ['ratio_unique_events_detected_alarm', 'ratio_events_kept',
               'ratio_unique_events_detected_accurately']
    x = np.arange(len(stages))
    width = 0.8 / len(chosen)

    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    for k, (_, r) in enumerate(chosen.iterrows()):
        values = [1.0] + [r[c] for c in columns]
        label = f"{r['Nightwatch_method']} | ±{r['window']}d | {r['classification_method']}"
        bars = ax.bar(x + (k - (len(chosen) - 1) / 2) * width, values, width, label=label)
        ax.bar_label(bars, fmt='{:.0%}', fontsize=8)
    ax.set_xticks(x, stages)
    ax.set_ylabel('Share of annotated events')
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, loc='upper right', fontsize=8)
    if configs == None:
        ax.set_title(f'Share of annotated events retained at each pipeline stage \n Top {top_n} models ranked by {rank_by}', fontsize=14)
    else:
        ax.set_title(f'Share of annotated events retained at each pipeline stage', fontsize=14)
    return fig

#%%
def plot_confusion(nightwatch_folder, nw_method, window, classifier, test_ids):
    """Confusion matrix (counts and row-normalised) for one configuration."""
    df = pd.read_csv(f'{nightwatch_folder}/cases_window_{window}d_anomalies_{nw_method}.csv')
    df = df[df['original_id'].isin(test_ids)].dropna(subset=['event_type', classifier])
    cm = confusion_matrix(df['event_type'].astype(int), df[classifier].astype(int),
                          labels=[0, 1, 2])
    normed = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, matrix, fmt, title in [(axes[0], cm, 'd', 'Counts'),
                                   (axes[1], normed, '.2f', 'Share of true class')]:
        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
            ax=ax, values_format=fmt, cmap='Blues', colorbar=False)
        ax.set_title(title)
    fig.suptitle(f'{nw_method} | ±{window}d | {classifier}')
    return fig

#%%
def plot_precision_recall(results):
    """Precision vs. recall of event alarms after classification, one panel per window.
    Black hollow markers are Nightwatch without a classifier (recall = 1)."""
    windows = sorted(results['window'].unique())
    nw_methods = list(results['Nightwatch_method'].unique())
    classifiers = list(results['classification_method'].unique())
    colors = dict(zip(classifiers, plt.cm.tab10.colors))
    markers = dict(zip(nw_methods, MARKERS))

    fig, axes = plt.subplots(1, len(windows), figsize=(5 * len(windows), 5),
                             sharex=True, sharey=True, squeeze=False,
                             layout='constrained')
    for ax, window in zip(axes[0], windows):
        sub = results[results['window'] == window]
        for _, r in sub.iterrows():
            ax.scatter(r['recall_event'], r['precision_event'], s=70, alpha=0.8,
                       color=colors[r['classification_method']],
                       marker=markers[r['Nightwatch_method']])

        # Baseline: Nightwatch alone keeps every alarm (recall = 1)
        for nw, group in sub.groupby('Nightwatch_method'):
            ax.scatter(1.0, group['alarm_precision'].iloc[0],
                       s=120, facecolors='none', edgecolors='black', linewidths=1.8,
                       marker=markers[nw])

        ax.set_title(f'Window ±{window} days')
        ax.set_xlabel('Recall of true alarms')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Precision of event alarms')

    handles = [Line2D([], [], marker='o', ls='', color=colors[c], label=c) for c in classifiers]
    handles += [Line2D([], [], marker=markers[n], ls='', color='grey', label=n) for n in nw_methods]
    handles += [Line2D([], [], marker='o', ls='', markerfacecolor='none',
                       color='black', label='Nightwatch only')]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, frameon=False)
    fig.suptitle('Alarm filtering: precision vs. recall of event alarms', fontsize=14)
    return fig

# %%

def plot_example(cid, d_window,nightwatch_folder, nw_m, method, ax, cases, ntl_data):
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
def plot_example_per_class(d_window,nightwatch_folder, nw_m, method, cases, ntl_data ):
    fig, ax = plt.subplots(2,2, figsize=(14, 8), layout='constrained')
    ax = ax.ravel()
    
    for i , event_type in enumerate(cases['event_type'].unique()):
        cid = cases[(cases['event_type'] == event_type) & (cases['split_event_type'] =='test')].sample(1, random_state=42).index
        plot_example(cid, d_window,nightwatch_folder, nw_m, method, ax[i], cases, ntl_data)
#%%
"""

import os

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

test_ids = cases[cases['split_event_type'] == 'test'].index
#%%
for nw_folder in ['Nightwatch_results_filter', 'Nightwatch_results_eq']:
    results = pd.read_csv(os.path.join(nw_folder,'results_evaluation_metrics.csv'))
    
    fig = plot_overview(results)
    fig.savefig(os.path.join(nw_folder,'overview_plot.png'))
    plt.close(fig)
    
    fig = plot_precision_recall(results)
    fig.savefig(os.path.join(nw_folder,'plot_precision_recall.png'))
    plt.close(fig)
    
    fig = plot_heatmaps(results, metric='f1_event')
    fig.savefig(os.path.join(nw_folder,'heatmap_f1_event.png'))
    plt.close(fig)
    
    fig = plot_heatmaps(results, metric='f1')
    fig.savefig(os.path.join(nw_folder,'heatmap_f1.png'))
    plt.close(fig)
    
    fig = plot_funnel(results,rank_by='ratio_unique_events_detected_accurately')
    fig.savefig(os.path.join(nw_folder,'funnel_plot.png'))
    plt.close(fig)
    
    windows = sorted(results['window'].unique())
    nw_methods = list(results['Nightwatch_method'].unique())
    classifiers = list(results['classification_method'].unique())
    
    os.makedirs(os.path.join(nw_folder,'confusion_matrix'), exist_ok=True)
    for nw_method in nw_methods:
        for d_window in windows:
            for classifier in classifiers:
                fig = plot_confusion(nw_folder, nw_method, d_window, classifier, test_ids)
                fig.savefig(os.path.join(nw_folder,'confusion_matrix',f'confusion_matrix_{nw_method}_{d_window}_{classifier}.png'))
                plt.close(fig)

    

# %%
"""

def plot_earliest_detection(d_window, embed_method , data_path, path_checkpoints):
    feature_dict = {'disaster': 0, 'conflict': 1, 'peace': 2}

    class_names = list(feature_dict.keys())
    class_ids = list(feature_dict.values())
    cases_window = pd.read_csv(os.path.join(data_path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    ntl_window   = pd.read_csv(os.path.join(data_path, f'ntl_data_{d_window}d.csv'))
    ntl_window['time'] = pd.to_datetime(ntl_window['time'])
    X_train_norm = ntl_window[ntl_window['split_event_type'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_train = cases_window.loc[X_train_norm.index, 'event_type_class'].values
     
    X_test_norm = ntl_window[ntl_window['split_event_type'] == 'test'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_test = cases_window.loc[X_test_norm.index, 'event_type_class'].values
    L = X_test_norm.shape[1]

    print(f'======== Load model: {embed_method} ============')
        
    tag = f"{path_checkpoints}/event_type_{d_window}_{embed_method}"
    meta = json.load(open(f"{tag}_meta.json"))
    if 'Mantis' in embed_method:
        #Load model
        mantis = Mantis(embed_method, d_window, tag , device= device, target_len=512, classes = {'disaster': 0, 'conflict': 1, 'peace': 2})
        mantis.load_trainer(X_train_norm, y_train)
        ## Classify using model
        y_pred = mantis.trainer.predict(mantis.to_mantis_input(X_test_norm))
        pred = pd.Series(y_pred, index=X_test_norm.index)
        cases_window[f'{embed_method}'] = cases_window.index.map(pred)
        #y_test = cases_window[cases_window['split_event_type'] == 'test']['event_type_class']
        test_accuracy = accuracy_score(y_test, y_pred)
        print(f'Test accuray for {embed_method} : {test_accuracy}')
        #accuracy_df.loc[d_window,embed_method] = test_accuracy
        
        classification_rep_test = classification_report(
        y_test, y_pred, labels=class_ids,
        target_names=class_names, zero_division=0)
        with open(f"Classification_report_and_plots/{embed_method}_{d_window}_classification_report_test.txt", 'w') as file:
            file.write(classification_rep_test)
            
        cm = confusion_matrix(y_test, y_pred, labels=class_ids)
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax)
        ax.set_title(f'Confusion matrix sliding windows , window = {d_window}, '
         f'embedding and classification method = {embed_method}')
        fig.tight_layout()
        fig.savefig(f'Classification_report_and_plots/{embed_method}_{d_window}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        
        torch.cuda.empty_cache()
        mantis = None
            
    #return cases_window[cases_window['split_event_type'] == 'test'], L
    PEACE = 2  

    # same test cases for every model (a missing prediction would otherwise count as wrong))
    test = cases_window[cases_window['split_event_type'] == 'test']
    events = test[test['event_position'].notna()].copy()
    peace = test[test['event_type_class'] == PEACE]
    # ASSUMPTION: event_position = 0-based index of the event day inside the window
    
    events['days_after'] = (L - 1 - events['event_position']).astype(int)

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    
    #for i, (m, dx) in enumerate(zip(embedding_methods, offsets)):
    color = ['darkgreen','blue']
    hits = [events[embed_method] != PEACE, events[embed_method] == events['event_type_class']]
    hits_line = ['-','--']
    hits_label = ['Events detected', 'Events detected with correct type']
    for i, hit in  enumerate(hits):
        g = hit.groupby(events['days_after']).agg(['sum', 'size'])
        p = g['sum'] / g['size']
        #    lo, hi = wilson(g['sum'], g['size'])
        ax.plot(g.index , p,
                    color=color[i], label=hits_label[i])
    #ax.axhline(test_accuracy,0,events['event_position'].max(), color='black', ls='--', label='Overall accuracy')    

    ax.set_title(f'Early detection performance of {embed_method} (±{d_window}-day window)')
    ax.set_ylabel('Recall')

    ax.set_xlabel('Days observed after the event day')
    ax.set_xticks(sorted(events['days_after'].unique()))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylim(p.min()-0.05, 1)
    ax.grid(alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    #fig.savefig(f'early_detection_{d_window}d.pdf', bbox_inches='tight')  # vector, for LaTeX
    fig.savefig(f'0Report_plots/early_detection_{d_window}_{embed_method}.png', bbox_inches='tight', dpi=300)
    plt.show()
    
