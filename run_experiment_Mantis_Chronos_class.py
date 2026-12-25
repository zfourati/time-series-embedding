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

# Import from our project


from src.utils.evaluation import (
    evaluate_embeddings, visualize_embeddings, 
    compare_classifiers, generate_classification_report
)
from src.utils.visualization import umap_plt, plot_embedding_comparison


import sys
sys.path.insert(0, "src")
from run_experiments import *


#%%
import torch.nn.functional as F
from mantis.architecture import Mantis8M
from mantis.architecture import MantisV2   
from mantis.trainer import MantisTrainer
from sklearn.utils.class_weight import compute_class_weight

from sklearn.preprocessing import StandardScaler

from chronos_bolt_classifier import fit_classifier, predict, save_classifier, load_classifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MANTIS_METHODS = {
    'Mantis-8M':    'mantis',
    'MantisPlus':   'mantis_plus',
    'Mantis-Utica': 'utica',
    'MantisV2':     'mantis_v2'}

CHECKPOINTS = {
    "mantis":      (Mantis8M, "paris-noah/Mantis-8M", None),
    "mantis_plus": (Mantis8M, "paris-noah/MantisPlus", None),
    "utica":       (Mantis8M, "fegounna/Utica", "3cff4f954191b5bf9839b7a41117e2b24e7693ab"),
    "mantis_v2":   (MantisV2, "paris-noah/MantisV2", None),
    'Chronos-T5-small':  'amazon/chronos-t5-small',
    'Chronos-Bolt-base': 'amazon/chronos-bolt-base',}

def to_mantis_input(X, target_len=512):
    X = torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1)
    return F.interpolate(X, size=target_len, mode="linear", align_corners=False).numpy()

def build_trainer(name):
    cls, ckpt, rev = CHECKPOINTS[name]
    net = cls(device=device)
    if ckpt.endswith(".pt"):
        state = torch.load(ckpt, map_location=device)
        net.load_state_dict(state)          # if this fails on keys, inspect `state.keys()`
    else:
        net = net.from_pretrained(ckpt, revision=rev) if rev else net.from_pretrained(ckpt)
    return MantisTrainer(device=device, network=net)

#%%
train_val_ratio = 0.5
#%%                      
#embedding_methods =['Mantis-8M', 'MantisPlus', 'Mantis-Utica', 'MantisV2', 'Chronos-Bolt-base' ]
embedding_methods =['Chronos-Bolt-base' ]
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

path = 'data/sliced_data_filter_missing_split'
path_checkpoints = 'ft_checkpoints_Mantis_Chronos_2511'
os.makedirs(path_checkpoints, exist_ok=True)

#%%
#Split data

#%%

for feature in feature_list:

    for d_window in [7, 14, 30]:
        print(f'===================={d_window} ===========================')
        cases_window = pd.read_csv(os.path.join(path, f'cases_window_{d_window}d.csv')).set_index('case_id')
        
        ntl_window   = pd.read_csv(os.path.join(path, f'ntl_data_{d_window}d.csv'))
        
        
        
        X_train_norm = ntl_window[ntl_window[f'split_{feature}'] == 'train'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        X_val_norm = ntl_window[ntl_window[f'split_{feature}'] == 'val'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        X_test_norm = ntl_window[ntl_window[f'split_{feature}'] == 'test'].pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        #X_full = ntl_window.pivot(index='case_id', columns='time_step', values='ntl_std').dropna()
        
        
        dataset_path = f'results_{timestamp}/{feature}/data_{str(d_window)}/data_{str(d_window)}'
        
        output_dir = f'plots_{timestamp}/{feature}/data_{str(d_window)}'
        

        y_train = cases_window.loc[X_train_norm.index, feature + '_class'].values
        y_val = cases_window.loc[X_val_norm.index, feature + '_class'].values
        y_test = cases_window.loc[X_test_norm.index, feature + '_class'].values
        
        y_train_labels = cases_window.loc[X_train_norm.index, feature].values
        y_val_labels = cases_window.loc[X_val_norm.index, feature ].values
        y_test_labels =cases_window.loc[X_test_norm.index, feature ].values
        
        X_train_512 = to_mantis_input(X_train_norm, target_len)
        X_val_512 = to_mantis_input(X_val_norm, target_len)
        X_test_512 = to_mantis_input(X_test_norm, target_len)


        for embed_method in embedding_methods:
            embed_name = embed_method +'-FT'
            tag = f"{path_checkpoints}/{feature}_{d_window}_{embed_method}"
            print(f"\nEvaluating embedding method: {embed_method}")
            # Run embedding
            try:
                start_time = time.time()
                
                if 'Mantis' in embed_method:
                    
                    model = build_trainer(MANTIS_METHODS[embed_method])

                    model.fit(X_train_512, y_train)
                    
                    train_emb = model.transform(X_train_512)
                    val_emb = model.transform(X_val_512)
                    probs_val = model.predict_proba(X_val_512)
                    y_pred_val = model.predict(X_val_512)
                    y_pred_test = model.predict(X_test_512)
                    
                    end_time = time.time()
                    time_taken = end_time - start_time 
                    
                    # Save fine tuning params
                    
                    torch.save(model.fine_tuned_model.state_dict(), f"{tag}_ftmodel_state.pt")
                    json.dump({"feature": feature, "d_window": d_window, "method": embed_method,
                            "fine_tuning_type": model.fine_tuning_type,
                            "n_classes": int(len(np.unique(y_train))),
                            "target_len": target_len, "classes": feature_dict[feature]},
                            open(f"{tag}_meta.json", "w"))
                else:
                    start_time = time.time()
                    chronos_checkpoint = 'amazon/'+ embed_method.lower()
                    model, hist = fit_classifier(X_train_norm.values, y_train,
                                                    X_val_norm.values, y_val,model_id=chronos_checkpoint,
                                                    n_classes=len(feature_dict[feature]),
                                                    device=str(device), epochs=30)
                                
                                
                    y_pred_val = predict(model, X_val_norm.values, str(device))
                    y_pred_test = predict(model, X_test_norm.values, str(device))
                              
                    end_time = time.time()
                    time_taken = end_time - start_time 
                    save_classifier(model, tag, meta={"feature": feature, "d_window": d_window})
                
                #Only create result folder when a model works
                os.makedirs(f'results_{timestamp}/{feature}/data_{str(d_window)}',exist_ok=True)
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
                plt.title(f'Confusion matrix: feature = {feature}, window = {d_window}, embedding and classification method = {embed_name}')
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
                del model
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
    'classification of sliding window data using chronos ONLY embedding and classification only on event type, train, val and test split using countries, ntl data std per window)',
    len(all_rows) > 0,
]
result_log.to_csv('result_log.csv', index=False)
# Save results

pd.DataFrame(results).to_csv(f'results_{timestamp}/all_results.csv', index=False)

