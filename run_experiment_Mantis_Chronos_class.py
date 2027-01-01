#%%
import torch
import torch._dynamo  # force torch's heavy lazy imports to load before TF/grpc/protobuf
import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, ConfusionMatrixDisplay, confusion_matrix
import geopandas as gpd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.utils.evaluation import (
    evaluate_embeddings, visualize_embeddings, 
)
from src.utils.visualization import umap_plt, plot_embedding_comparison
#from mantis_classifier import Mantis
from src.embeddings import (
        chronos_bolt_classifier_fit_classifier, chronos_bolt_classifier_predict, 
    chronos_bolt_classifier_save_classifier, chronos_bolt_classifier_load_classifier, chronos_bolt_classifier_embedding,
    chronos2_classifier_fit_classifier, chronos2_classifier_predict, 
    chronos2_classifier_save_classifier, chronos2_classifier_load_classifier, chronos2_classifier_embedding, Mantis
)
import sys
sys.path.insert(0, "src")
#import  chronos_bolt_classifier #import fit_classifier, predict, save_classifier, load_classifier
#import  chronos2_classifier
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%                      
embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base' ]

embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-2' ]

target_len=512
all_results = {}   # {"<feature>_<window>": results_dict}
all_rows = []      # flat rows for one combined CSV
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


results = []
feature_list = ['event_type']
feature_dict = {'event_type': {'disaster': 0, 'conflict': 1, 'peace': 2},
 'Continent': {'Asia': 0,
  'South America': 1,
  'North America': 2,
  'Oceania': 3,
  'Africa': 4,
  'Europe': 5}}

    
colors = {'Continent': {
            'Africa':'green', 
            'Asia': 'red',
            'Europe': 'darkviolet',
            'North America': 'blue',
            'South America': 'darkorange',
            'Oceania': 'mediumturquoise'}, 
            'event_type': {'conflict': 'tomato',  'disaster': 'mediumseagreen',  'peace': 'deeppink'}}


version_name = '_city'
path = 'data/sliced_data'+ version_name
path_checkpoints = 'ft_checkpoints_Mantis_Chronos' + version_name
os.makedirs(path_checkpoints, exist_ok=True)

#%%

for feature in feature_list:

    for d_window in [7, 14, 30]:
        print(f'===================={d_window} ===========================')
        cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
        
        ntl_window   = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
        
        
        
        X_train_norm = ntl_window[ntl_window[f'split_event_type'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        X_val_norm = ntl_window[ntl_window[f'split_event_type'] == 'val'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        X_test_norm = ntl_window[ntl_window[f'split_event_type'] == 'test'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
 
        dataset_path = f'results_ft_{version_name}/results_{timestamp}/event_type/data_{str(d_window)}/data_{str(d_window)}'
        
        output_dir = f'plots_ft_{version_name}/plots_{timestamp}/event_type/data_{str(d_window)}'
        

        y_train = cases_window.loc[X_train_norm.index, feature + '_class'].values
        y_val = cases_window.loc[X_val_norm.index, feature + '_class'].values
        y_test = cases_window.loc[X_test_norm.index, feature + '_class'].values
        
        y_train_labels = cases_window.loc[X_train_norm.index, feature].values
        y_val_labels = cases_window.loc[X_val_norm.index, feature ].values
        y_test_labels =cases_window.loc[X_test_norm.index, feature ].values
        
    

        for embed_method in embedding_methods:
            embed_name = embed_method +'-FT'
            tag = f"{path_checkpoints}/event_type_{d_window}_{embed_method}"
            print(f"\nEvaluating embedding method: {embed_method}")
            # Run embedding
            try:
                start_time = time.time()
                
                if 'Mantis' in embed_method:
                    mantis = Mantis(embed_method, d_window, tag , device= device, target_len=512, classes = {'disaster': 0, 'conflict': 1, 'peace': 2})
                    
                    
                    y_pred_val, y_pred_test = mantis.finetune_classifier(X_train=X_train_norm, y_train=y_train, X_val=X_val_norm, y_val=y_val, X_test= X_test_norm, y_test= y_test, save_trainer=True)
                    
                    end_time = time.time()
                    time_taken = end_time - start_time 
                    train_emb = mantis.calculate_embedding(X_train_norm)
                    
                elif embed_method == 'Chronos-2':
                    start_time = time.time()
                    chronos_checkpoint = 'amazon/'+ embed_method.lower()
                    model, hist = chronos2_classifier_fit_classifier(X_train_norm.values, y_train,
                                                    X_val_norm.values, y_val,model_id=chronos_checkpoint,
                                                    n_classes=len(feature_dict[feature]),
                                                    device=str(device), epochs=30)
                                
                                
                    y_pred_val = chronos2_classifier_predict(model, X_val_norm.values, str(device))
                    y_pred_test = chronos2_classifier_predict(model, X_test_norm.values, str(device))
                              
                    end_time = time.time()
                    time_taken = end_time - start_time 
                    chronos2_classifier_save_classifier(model, tag, meta={"feature": feature, "d_window": d_window})
                    
                                      
                else:
                    start_time = time.time()
                    chronos_checkpoint = 'amazon/'+ embed_method.lower()
                    model, hist = chronos_bolt_classifier_fit_classifier(X_train_norm.values, y_train,
                                                    X_val_norm.values, y_val,model_id=chronos_checkpoint,
                                                    n_classes=len(feature_dict[feature]),
                                                    device=str(device), epochs=30)
                                
                                
                    y_pred_val = chronos_bolt_classifier_predict(model, X_val_norm.values, str(device))
                    y_pred_test = chronos_bolt_classifier_predict(model, X_test_norm.values, str(device))
                              
                    end_time = time.time()
                    time_taken = end_time - start_time 
                    chronos_bolt_classifier_save_classifier(model, tag, meta={"feature": feature, "d_window": d_window})
                    
                  
                model = None
                mantis = None
                #Only create result folder when a model works
                os.makedirs(f'results_ft_{version_name}/results_{timestamp}/event_type/data_{str(d_window)}',exist_ok=True)
                os.makedirs(output_dir ,exist_ok=True)  
                
                score_val = accuracy_score(y_val, y_pred_val)
                score_test = accuracy_score(y_test, y_pred_test)
                
                # Generate classification report
                classification_rep_val = classification_report(y_val, y_pred_val, target_names=feature_dict[feature].keys())
                classification_rep_test = classification_report(y_test, y_pred_test, target_names=feature_dict[feature].keys())
                namee = f'{dataset_path}_{embed_name}'
                
                filename_val = f"{namee}_classification_report_val.txt"
                filename_test = f"{namee}_classification_report_test.txt"
                with open(filename_val, 'w') as file:
                    file.write(classification_rep_val)
                with open(filename_test, 'w') as file:
                    file.write(classification_rep_test)
                
                #print(f"Classification report saved as {filename}")
                # Generate and plot confusion matrix
                cm = confusion_matrix(y_test, y_pred_test)
                disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=feature_dict[feature].keys())
                
                plt.Figure(figsize=(10, 8))
                disp.plot()
                plt.title(f'Confusion matrix: feature = event_type, window = {d_window}, embedding and classification method = {embed_name}')
                plt.tight_layout()
                plt.savefig(f'{namee}_confusion_matrix.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                
                print(f"    Accuracy: {score_test:.4f}, Time: {time_taken:.2f}s")
                
                # Store results
                results.append({
                    'feature': feature,
                    'window': d_window,
                    'embedding': embed_name,
                    'classifier': embed_name,
                    'accuracy_val': score_val,
                    'accuracy_test': score_test,
                    'time': time_taken,
                    'params': tag,
                    'error': timestamp
                })
                
                torch.cuda.empty_cache()

                
                # Visualize embeddings
                try:
                    # For other methods, use visualize_embeddings from evaluation module
                    fig = visualize_embeddings(
                    train_emb,labels= y_train_labels, method='umap', colors= colors[feature],
                    title=f'{embed_name.upper()} Embedding Visualization (window = {d_window})'
                            )
                    fig.savefig(os.path.join(output_dir, f'{embed_name}_umap_visualization.png'))
                    plt.close(fig)
                except Exception as viz_error:
                    print(f"  - Warning: Visualization failed: {viz_error}")

                
                    
            except Exception as e:
                print(f"Error with embedding method {embed_method}: {e}")
                
                results.append({
                                    'feature': feature,
                                    'window': d_window,
                                    'embedding': embed_name,
                                    'classifier': embed_name,
                                    'accuracy': None,
                                    'time': None,
                                    'params': None,
                                    'error': str(e)
                                })

                
        


#%%
cols = ['timestamp', 'message', 'success']

if os.path.exists('result_log.csv'):
    result_log = pd.read_csv('result_log.csv')
    for c in cols:                       # old logs may lack some columns
        if c not in result_log.columns:
            result_log[c] = None
else:
    result_log = pd.DataFrame(columns=cols)

result_log.loc[len(result_log)] = [
    timestamp,
    'equilibrated classes',
    len(all_rows) > 0,
]
result_log.to_csv('result_log.csv', index=False)
# Save results

pd.DataFrame(results).to_csv(f'results_ft_{version_name}/results_{timestamp}/all_results.csv', index=False)

