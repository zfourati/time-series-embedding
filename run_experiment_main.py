#%%
import gc
import json
import os
import sys
import time
from datetime import datetime

import torch
import torch._dynamo  # force torch's heavy lazy imports to load before TF/grpc/protobuf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    ConfusionMatrixDisplay, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#from mantis_classifier import Mantis
#import chronos_bolt_classifier # import fit_classifier, predict, save_classifier, load_classifier
#import chronos2_classifier

# Import from our project
from src.embeddings import (
    pca_embedding, lle_embedding, umap_embedding, 
    wavelet_embedding, fft_embedding, AE_embedding,
    graph_embedding, tda_embedding, 
    nnclr_cnn_embedding, nnclr_lstm_embedding, mantis_embedding, chronos_embedding, chronos2_embedding,
    tivit_embedding, concat_embeddings, ts2vec_embedding,
        chronos_bolt_classifier_fit_classifier, chronos_bolt_classifier_predict, 
    chronos_bolt_classifier_save_classifier, chronos_bolt_classifier_load_classifier, chronos_bolt_classifier_embedding,
    chronos2_classifier_fit_classifier, chronos2_classifier_predict, 
    chronos2_classifier_save_classifier, chronos2_classifier_load_classifier, chronos2_classifier_embedding, Mantis
)
from src.classifiers import (
    optimize_LOGRG, optimize_DT, optimize_RF, optimize_KNN,
    optimize_XGBOOST, optimize_SVM, optimize_MLP, optimize_NB,
)
from src.utils.preprocessing import load_dataset, prepare_dataset
from src.utils.evaluation import (
    evaluate_embeddings, visualize_embeddings,
    compare_classifiers, generate_classification_report,
)
from src.utils.visualization import umap_plt, plot_embedding_comparison

sys.path.insert(0, "src")

from run_experiments import run_embedding_experiment, run_classifier_experiment

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%
def free_gpu():
    """Release Python and CUDA memory (also called on the error path)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


#%%

from data_loader import load_data
from windowing import calculate_window

cases, ntl_data = load_data()

#%%


feature_dict = {
    'event_type': {'disaster': 0, 'conflict': 1, 'peace': 2},
    'Continent': {
        'Asia': 0,
        'South America': 1,
        'North America': 2,
        'Oceania': 3,
        'Africa': 4,
        'Europe': 5,
    },
}

colors = {
    'Continent': {
        'Africa': 'green',
        'Asia': 'red',
        'Europe': 'darkviolet',
        'North America': 'blue',
        'South America': 'darkorange',
        'Oceania': 'mediumturquoise',
    },
    'event_type': {'conflict': 'tomato', 'disaster': 'mediumseagreen', 'peace': 'deeppink'},
}

#%%

embedding_methods = [
    'No-embed', 'pca', 'lle', 'wavelet', 'fft', 'autoencoder', 'graph', 'tda', 'umap',
    'nnclr_cnn', 'nnclr_lstm', 'TiViT-CLIP-B16', 'TiViT-CLIP-H14', 'TiViT+MantisV2', 'TS2Vec',
    'Chronos-Bolt-base', 'Mantis-8M', 'MantisV2', 'Chronos-T5-small',
    'Mantis-8M-FT', 'MantisV2-FT', 'Chronos-Bolt-base-FT', 'Chronos-T5-small-FT'
]
embedding_methods = [ 'Chronos-2-FT']
feature_list = ['event_type', 'Continent']                  
feature_list = ['Continent']
classifiers = ['logreg', 'dt', 'rf', 'knn', 'xgboost', 'svm', 'nb','mlp']
#classifiers = ['mlp']
#%%
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
all_results = {}   # {"<feature>_<window>": results_dict}
all_rows = []      # flat rows for one combined CSV

path_checkpoints = f'ft_checkpoints/ft_checkpoints_Mantis_Chronos_{timestamp}'


def make_pivot(ntl_window, feature, split, d_window):
    """Pivot one split to (case_id x time_step) and report how many cases dropna() removes."""
    pivot = ntl_window[ntl_window[f'split_{feature}'] == split].pivot(
        index='case_id', columns='time_step', values='ntl_std')
    n_before = len(pivot)
    pivot = pivot.dropna()
    if len(pivot) != n_before:
        print(f"  [warn] {feature}, window {d_window}, {split}: "
              f"dropna() removed {n_before - len(pivot)} of {n_before} cases")
    return pivot

#%%
for d_window in [7, 14, 30]:

    for feature in feature_list:
        cases_window, ntl_window = calculate_window(ntl_data, cases, d_window,feature)
        class_names = list(feature_dict[feature].keys())
        class_ids = list(feature_dict[feature].values())

        results = {
            'dataset': feature + '_' + str(d_window),
            'embedding_results': {},
            'classifier_results': {},
            'combined_results': {},
        }
        X_train_norm = make_pivot(ntl_window, feature, 'train', d_window)
        X_val_norm = make_pivot(ntl_window, feature, 'val', d_window)
        X_test_norm = make_pivot(ntl_window, feature, 'test', d_window)

        dataset_path = f'results_experiment/results_{timestamp}/{feature}/data_{str(d_window)}/data_{str(d_window)}'
        os.makedirs(f'results_experiment/results_{timestamp}/{feature}/data_{str(d_window)}', exist_ok=True)

        output_dir = f'plots_experiment/plots_{timestamp}/{feature}/data_{str(d_window)}'
        os.makedirs(output_dir, exist_ok=True)

        y_train = cases_window.loc[X_train_norm.index, feature + '_class'].values
        y_val = cases_window.loc[X_val_norm.index, feature + '_class'].values
        y_test = cases_window.loc[X_test_norm.index, feature + '_class'].values

        y_train_labels = cases_window.loc[X_train_norm.index, feature].values
        y_val_labels = cases_window.loc[X_val_norm.index, feature].values
        y_test_labels = cases_window.loc[X_test_norm.index, feature].values

        for embed_method in embedding_methods:
            print(f"\nEvaluating embedding method: {embed_method}")
            mantis = None
            try:
                if '-FT' in embed_method:
                    embed_name = embed_method.split('-FT')[0]
                    os.makedirs(path_checkpoints, exist_ok=True)
                    tag = f"{path_checkpoints}/{feature}_{d_window}_{embed_name}"
                    
                    namee = f'{dataset_path}_{embed_method}'
                    train_emb = None  

                    if 'Mantis' in embed_method:
                        start_time = time.time()
                        # NOTE: check what Mantis expects for `classes` (dict, list or count?)
                        mantis = Mantis(embed_name, d_window, tag, device=device,
                                        target_len=512, classes=feature_dict[feature])

                        y_pred_val, y_pred_test = mantis.finetune_classifier(
                            X_train=X_train_norm, y_train=y_train,
                            X_val=X_val_norm, y_val=y_val,
                            X_test=X_test_norm, y_test=y_test,
                            save_trainer=True)

                        time_taken = time.time() - start_time
                        train_emb = mantis.calculate_embedding(X_train_norm)
                        
                    elif  embed_method == 'Chronos-2-FT':
                        start_time = time.time()
                        chronos_checkpoint = 'amazon/' + embed_name.lower()
                        model, hist = chronos2_classifier_fit_classifier(
                            X_train_norm.values, y_train,
                            X_val_norm.values, y_val, model_id=chronos_checkpoint,
                            n_classes=len(feature_dict[feature]),
                            device=str(device), epochs=30)
                        y_pred_val = chronos2_classifier_predict(model, X_val_norm.values, str(device))
                        y_pred_test = chronos2_classifier_predict(model, X_test_norm.values, str(device))
                        
                        try:
                            train_emb, val_emb, test_emb = chronos2_classifier_embedding(model, X_train_norm, X_val_norm, X_test_norm, batch_size=64)
                        except Exception as e:
                            print(f"  - Warning: Failed to compute embeddings from Chronos-2 model: {e}")
                            train_emb, val_emb, test_emb = None, None, None

                        time_taken = time.time() - start_time
                        chronos2_classifier_save_classifier(model, tag, meta={"feature": feature, "d_window": d_window})
                        del model
                    elif 'Chronos' in embed_method:
                        start_time = time.time()
                        chronos_checkpoint = 'amazon/' + embed_name.lower()
                        model, hist = chronos_bolt_classifier_fit_classifier(
                            X_train_norm.values, y_train,
                            X_val_norm.values, y_val, model_id=chronos_checkpoint,
                            n_classes=len(feature_dict[feature]),
                            device=str(device), epochs=30)
                        y_pred_val = chronos_bolt_classifier_predict(model, X_val_norm.values, str(device))
                        y_pred_test = chronos_bolt_classifier_predict(model, X_test_norm.values, str(device))
                        train_emb = chronos_bolt_classifier_embedding(model, X_train_norm)

                        time_taken = time.time() - start_time
                        chronos_bolt_classifier_save_classifier(model, tag, meta={"feature": feature, "d_window": d_window})
                        del model

                    else:
                        raise ValueError(f"Unrecognised fine-tuning method: {embed_method}")

                    
                    test_score = accuracy_score(y_test, y_pred_test)
                    val_score = accuracy_score(y_val, y_pred_val)

                    classification_rep_test = classification_report(
                        y_test, y_pred_test, labels=class_ids,
                        target_names=class_names, zero_division=0)
                    with open(f"{namee}_classification_report_test.txt", 'w') as file:
                        file.write(classification_rep_test)

                    # Store embedding results
                    results['embedding_results'][embed_method] = {
                        'time': time_taken,
                        'shape': train_emb.shape if hasattr(train_emb, 'shape') else None,
                    }

                    
                    results['combined_results'].setdefault(embed_method, {})
                    results['combined_results'][embed_method][embed_method] = {
                        'accuracy': test_score,
                        'val_accuracy': val_score,
                        'params': tag,          # checkpoint path, not hyperparameters
                        'time': time_taken,
                        'error': None,         
                    }
                    print(f"    Test accuracy: {test_score:.4f}, Val accuracy: {val_score:.4f}, "
                          f"Time: {time_taken:.2f}s")

                    try:
                        # UMAP only when we actually have an embedding 
                        if train_emb is not None:
                            fig = visualize_embeddings(
                                train_emb, labels=y_train_labels, method='umap',
                                colors=colors[feature],
                                title=f'{embed_method.upper()} Embedding Visualization (window = {d_window})')
                            fig.savefig(os.path.join(output_dir, f'{embed_method}_umap_visualization.png'))
                            plt.close(fig)

            
                        cm = confusion_matrix(y_test, y_pred_test, labels=class_ids)
                        fig, ax = plt.subplots(figsize=(10, 8))
                        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
                        disp.plot(ax=ax)
                        ax.set_title(f'Confusion matrix: feature = {feature}, window = {d_window}, '
                                     f'embedding and classification method = {embed_name}')
                        fig.tight_layout()
                        fig.savefig(f'{namee}_confusion_matrix.png', dpi=300, bbox_inches='tight')
                        plt.close(fig)

                    except Exception as viz_error:
                        print(f"  - Warning: Visualization failed: {viz_error}")
                        plt.close('all')

                else:
                    # Run embedding
                    if embed_method == 'No-embed':
                        train_emb, val_emb, test_emb, embed_time = X_train_norm, X_val_norm, X_test_norm, 0
                    elif 'Mantis' in embed_method:
                        # NOTE: this also matches 'TiViT+MantisV2'; make sure
                        # run_embedding_experiment handles that name as intended.
                        # (The dead `'pretrain' in embed_method` branch was removed.)
                        train_emb, val_emb, test_emb, embed_time = run_embedding_experiment(
                            X_train_norm, X_val_norm, X_test_norm, y_train, y_val, y_test, embed_method)
                    else:
                        train_emb, val_emb, test_emb, embed_time = run_embedding_experiment(
                            X_train_norm.values, X_val_norm.values, X_test_norm.values,
                            y_train, y_val, y_test, embed_method)

                    # Store embedding results
                    results['embedding_results'][embed_method] = {
                        'time': embed_time,
                        'shape': train_emb.shape if hasattr(train_emb, 'shape') else None,
                    }

                    # Visualize embeddings
                    try:
                        if embed_method in ['nnclr_cnn', 'nnclr_lstm']:
                            umap_plt(
                                train_emb, val_emb, test_emb,
                                y_train_labels, y_val_labels, y_test_labels,
                                f"{embed_method.upper()} Embedding (window = {d_window})",
                                colors=colors[feature],
                                filename=os.path.join(output_dir, f'{embed_method}_umap_visualization.png'))
                        else:
                            fig = visualize_embeddings(
                                train_emb, labels=y_train_labels, method='umap',
                                colors=colors[feature],
                                title=f'{embed_method.upper()} Embedding Visualization (window = {d_window})')
                            fig.savefig(os.path.join(output_dir, f'{embed_method}_umap_visualization.png'))
                            plt.close(fig)
                    except Exception as viz_error:
                        print(f"  - Warning: Visualization failed: {viz_error}")
                        plt.close('all')

                    # Run classifier experiments
                    for clf_name in classifiers:
                        print(f"  - Testing classifier: {clf_name}")
                        experiment_name = f"{dataset_path}_{embed_method}_{clf_name}"

                        try:
                            best_params, test_score, clf_time = run_classifier_experiment(
                                train_emb, val_emb, test_emb, y_train, y_val, y_test,
                                clf_name, experiment_name,
                                labels=class_names, plot_cm=True)

                            results['combined_results'].setdefault(embed_method, {})
                            results['combined_results'][embed_method][clf_name] = {
                                'accuracy': test_score,
                                'params': best_params,
                                'time': clf_time,
                                'error': None, 
                            }
                            print(f"    Accuracy: {test_score:.4f}, Time: {clf_time:.2f}s")

                        except Exception as e:
                            print(f"    Error with classifier {clf_name}: {e}")
                          
                            results['combined_results'].setdefault(embed_method, {})
                            results['combined_results'][embed_method][clf_name] = {
                                'error': str(e),
                            }
                            plt.close('all')

            except Exception as e:
                print(f"Error with embedding method {embed_method}: {e}")
                results['embedding_results'][embed_method] = {'error': str(e)}
         
                results['combined_results'].setdefault(embed_method, {})
                results['combined_results'][embed_method].setdefault(
                    'all' if '-FT' not in embed_method else embed_method,
                    {'error': str(e)})
                plt.close('all')

            finally:
          
                mantis = model = hist = train_emb = val_emb = test_emb = None
                free_gpu()

        # Save results
        all_results[feature + '_' + str(d_window)] = results
        for emb, clfs in results['combined_results'].items():
            for clf, m in clfs.items():
                all_rows.append({
                    'feature': feature,
                    'window': d_window,
                    'embedding': emb,
                    'classifier': clf,
                    'accuracy': m.get('accuracy'),
                    'val_accuracy': m.get('val_accuracy'),
                    'time': m.get('time'),
                    'params': m.get('params'),
                    'error': m.get('error'),
                    'timestamp': timestamp,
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

n_ok = sum(1 for r in all_rows if r['error'] is None and r['accuracy'] is not None)
n_err = sum(1 for r in all_rows if r['error'] is not None)

result_log.loc[len(result_log)] = [
    timestamp,
    f'{n_ok} ok / {n_err} errors',
    n_ok > 0,
]
result_log.to_csv('result_log.csv', index=False)

pd.DataFrame(all_rows).to_csv(f'results_experiment/results_{timestamp}/all_results.csv', index=False)

with open(f'results_experiment/results_{timestamp}/all_results.json', 'w') as f:
    json.dump(all_results, f, indent=2, default=str)   # default=str handles numpy types / params