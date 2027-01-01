import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
#from nightwatch import NightWatch
from src.embeddings import (
        chronos_bolt_classifier_fit_classifier, chronos_bolt_classifier_predict, 
    chronos_bolt_classifier_save_classifier, chronos_bolt_classifier_load_classifier, chronos_bolt_classifier_embedding,
    chronos2_classifier_fit_classifier, chronos2_classifier_predict, 
    chronos2_classifier_save_classifier, chronos2_classifier_load_classifier, chronos2_classifier_embedding, Mantis
)

import itertools
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    ConfusionMatrixDisplay, confusion_matrix,
)
feature_dict = {'disaster': 0, 'conflict': 1, 'peace': 2}

class_names = list(feature_dict.keys())
class_ids = list(feature_dict.values())

import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embedding_colors = {'Mantis-8M':sns.color_palette('colorblind', 10)[1], 'MantisPlus':sns.color_palette('colorblind', 10)[2],
                    'Mantis-Utica':sns.color_palette('colorblind', 10)[3], 'MantisV2':sns.color_palette('colorblind', 10)[4], 
                    'Chronos-2': sns.color_palette('colorblind', 10)[0]}

#%%
from data_loader import load_data
cases, ntl_data = load_data()

#%%

version_name = '_city'
path_checkpoints = 'ft_checkpoints_Mantis_Chronos' + version_name
sliced_data_path = 'data/sliced_data' + version_name
nightwatch_folder = 'Nightwatch_results' + version_name

os.makedirs(nightwatch_folder, exist_ok=True)

embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2',  'Chronos-2']

#%%

for d_window in [7, 14,30]:
    cases_window = pd.read_csv(os.path.join(sliced_data_path, f'cases_window_{d_window}d.csv')).set_index('case_id')
    ntl_window   = pd.read_csv(os.path.join(sliced_data_path, f'ntl_data_{d_window}d.csv'))
    ntl_window['time'] = pd.to_datetime(ntl_window['time'])
    X_train_norm = ntl_window[ntl_window['split_event_type'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_train = cases_window.loc[X_train_norm.index, 'event_type_class'].values
     
    X_test_norm = ntl_window[ntl_window['split_event_type'] == 'test'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
    y_test = cases_window.loc[X_test_norm.index, 'event_type_class'].values
    
    for embed_method in embedding_methods:
        print(f'======== Load model: {embed_method} ============')
        
        tag = f"{path_checkpoints}/event_type_{d_window}_{embed_method}"
        meta = json.load(open(f"{tag}_meta.json"))
        if 'Mantis' in embed_method:
            #Load model
            mantis = Mantis(embed_method, d_window, tag , device= device, target_len=512, classes = {'disaster': 0, 'conflict': 1, 'peace': 2})
            mantis.load_trainer(X_train_norm, y_train)
            ## Classify using model
            y_pred = mantis.trainer.predict(mantis.to_mantis_input(X_test_norm))
            
        elif embed_method == 'Chronos-2':
            chronos_checkpoint = 'amazon/'+ embed_method.lower()
            model = chronos2_classifier_load_classifier(tag,
                                                    n_classes=3,
                                                    model_id=chronos_checkpoint,   # same base model as training
                                                    device=str(device))
            y_pred = chronos2_classifier_predict(model, X_test_norm.values, str(device))                 
            
        else: # Chronos
            chronos_checkpoint = 'amazon/'+ embed_method.lower()
            model = chronos_bolt_classifier_load_classifier(tag,
                                                    n_classes=3,
                                                    model_id=chronos_checkpoint,   # same base model as training
                                                    device=str(device))
            y_pred = chronos_bolt_classifier_predict(model, X_test_norm.values, str(device))       
            
                            
        pred = pd.Series(y_pred, index=X_test_norm.index)
        cases_window[f'{embed_method}'] = cases_window.index.map(pred)
        y_test = cases_window[cases_window['split_event_type'] == 'test']['event_type_class']
        test_accuracy = accuracy_score(y_test, y_pred)
        print(f'Test accuray for {embed_method} : {test_accuracy}')
        
            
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
        model = None
    PEACE = 2   # use 'peace' if your labels/predictions are strings



    # same test cases for every model (a missing prediction would otherwise count as wrong)
    test = cases_window[cases_window['split_event_type'] == 'test'].dropna(subset=embedding_methods)
    events = test[test['event_position'].notna()].copy()
    peace = test[test['event_type_class'] == PEACE]

    # ASSUMPTION: event_position = 0-based index of the event day inside the window
    L = X_test_norm.shape[1]
    events['days_after'] = (L - 1 - events['event_position']).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    
    ymin = 0.9
    for i, m  in enumerate(embedding_methods):
        color = embedding_colors[m]
        hits = [events[m] != PEACE, events[m] == events['event_type_class']]

        for ax, hit in zip(axes, hits):
            g = hit.groupby(events['days_after']).agg(['sum', 'size'])
            p = g['sum'] / g['size']
            ymin = min(ymin,p.min())
            #lo, hi = wilson(g['sum'], g['size'])
            ax.plot(g.index , p,
                    #marker='o',
                    color=color, label=m)
            #ax.axhline(p.mean(), xmin= 0, xmax = events['event_position'].max(), ls='--',color=color, label=m)
        

    axes[0].set_title('Event detected')
    axes[1].set_title('Event detected with correct type')
    axes[0].set_ylabel('Recall')
    for ax in axes:
        ax.set_xlabel('Days observed after the event day')
        if d_window <30:
            ax.set_xticks(sorted(events['days_after'].unique()))
        else:
            ax.set_xticks(sorted(events['days_after'].unique())[::5])
        ax.set_ylim(ymin-0.05, 1)
        ax.grid(alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.suptitle(f'Early detection performance of finetuned Foundation Models (±{d_window}-day window)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,title='Finetuned Foundation models')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    #fig.savefig(f'early_detection_{d_window}d.pdf', bbox_inches='tight')  # vector, for LaTeX
    fig.savefig(f'0Report_plots/early_detection_{d_window}d.png', bbox_inches='tight', dpi=300)
    plt.show()
    