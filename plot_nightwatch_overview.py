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
from Nightwatch_classification.plot_results import plot_overview
import torch
torch.cuda.empty_cache()

CLASS_NAMES = ['disaster', 'conflict', 'peace']   # codes 0, 1, 2
MARKERS = ['o', 's', '^', 'D']
embedding_colors = {'Mantis-8M':'saddlebrown', 'MantisPlus':sns.color_palette('colorblind', 10)[2],
                    'Mantis-Utica':sns.color_palette('colorblind', 10)[3], 'MantisV2':sns.color_palette('colorblind', 10)[0], 
                    'Chronos-2': sns.color_palette('colorblind', 10)[4],'Chronos-Bolt-base': sns.color_palette('colorblind', 10)[5],
                    'Chronos-T5-small': sns.color_palette('colorblind', 10)[6]}
#%%
results = pd.read_csv('Nightwatch_results_city/results_evaluation_metrics.csv')
#%%
def plot_overview_fp(results):
    """Event precision vs. share of events kept, one panel per window.
    Black hollow markers are Nightwatch without a classifier."""
    windows = sorted(results['window'].unique())
    nw_methods = list(results['Nightwatch_method'].unique())
    classifiers = list(results['classification_method'].unique())
    colors = embedding_colors#dict(zip(classifiers, plt.cm.tab10.colors))
    markers = dict(zip(nw_methods, MARKERS))

    fig, axes = plt.subplots(1, len(windows), figsize=(5 * len(windows), 5),
                             sharex=True,sharey=True, squeeze=False,
                             layout='constrained')
    for ax, window in zip(axes[0], windows):
        sub = results[results['window'] == window]
        for _, r in sub.iterrows():
            ax.scatter(r['ratio_events_kept'], r['fp_event'], s=70, alpha=0.8,
                       color=colors[r['classification_method']],
                       marker=markers[r['Nightwatch_method']])
        for nw, group in sub.groupby('Nightwatch_method'):
            base = group.iloc[0]
            ax.scatter(base['ratio_unique_events_detected_alarm'], base['fp_alarm'],
                       s=120, facecolors='none', edgecolors='black', linewidths=1.8,
                       marker=markers[nw])
        ax.set_title(f'Window ±{window} days')
        ax.set_xlabel('Event Recall')
        #ax.set_ylabel('Number of false alarms')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Number of false alarms')

    handles = [Line2D([], [], marker='o', ls='', color=colors[c], label=c) for c in classifiers]
    handles += [Line2D([], [], marker=markers[n], ls='', color='grey', label=n) for n in nw_methods]
    handles += [Line2D([], [], marker='o', ls='', markerfacecolor='none',
                       color='black', label='Nightwatch only')]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, frameon=False)
    fig.suptitle('Effect of the classifier on Nightwatch false alarms and event recall',
             fontsize=14)
    fig.savefig('0Report_plots/overview_plot_fp.png', bbox_inches='tight', dpi=300)
    
plot_overview_fp(results)
# %%
def plot_overview_precision(results):
    """Event precision vs. share of events kept, one panel per window.
    Black hollow markers are Nightwatch without a classifier."""
    windows = sorted(results['window'].unique())
    nw_methods = list(results['Nightwatch_method'].unique())
    classifiers = list(results['classification_method'].unique())
    colors = embedding_colors#dict(zip(classifiers, plt.cm.tab10.colors))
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
        ax.set_xlabel('Recall')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Precision of event alarms')

    handles = [Line2D([], [], marker='o', ls='', color=colors[c], label=c) for c in classifiers]
    handles += [Line2D([], [], marker=markers[n], ls='', color='grey', label=n) for n in nw_methods]
    handles += [Line2D([], [], marker='o', ls='', markerfacecolor='none',
                       color='black', label='Nightwatch only')]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, frameon=False)
    fig.suptitle('Effect of the classifier on Nightwatch alarm precision and event recall',
             fontsize=14)
    fig.savefig('0Report_plots/overview_plot_precision.png', bbox_inches='tight', dpi=300)
    
plot_overview_precision(results)
# %%
