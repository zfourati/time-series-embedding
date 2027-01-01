import torch
import torch._dynamo  # force torch's heavy lazy imports to load before TF/grpc/protobuf
import sys

import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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
    chronos2_classifier_save_classifier, chronos2_classifier_load_classifier, chronos2_classifier_embedding, Mantis)

from src.classifiers import (
    optimize_LOGRG, optimize_DT, optimize_RF, optimize_KNN, 
    optimize_XGBOOST, optimize_SVM, optimize_MLP, optimize_NB
)
from src.utils.preprocessing import load_dataset, prepare_dataset
from src.utils.evaluation import (
    evaluate_embeddings, visualize_embeddings, 
    compare_classifiers, generate_classification_report
)
from src.utils.visualization import umap_plt, plot_embedding_comparison
from run_experiments import run_embedding_experiment, run_classifier_experiment

sys.path.insert(0, "src")

from data_loader import load_data
from windowing import calculate_window
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cases, ntl_data = load_data()
output_dir = 'results_embedding_comparison'
os.makedirs(output_dir, exist_ok=True)

embedding_methods = ['No-embed','Chronos-2',
 'Chronos-2-FT',
 'pca',
 'lle',
 'umap',
 'wavelet',
 'fft',
 'graph',
 'autoencoder',
 'nnclr_cnn',
 'nnclr_lstm',
 'TS2Vec',
 'MantisV2',
 'MantisV2-FT',
 'TiViT-CLIP-H14',
 'TiViT+MantisV2',
 ]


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

# No need to re finetune the models if they have already been finetuned and saved in the checkpoints directory
ft_checkpoints = {'MantisV2-FT': '20261224_003037',
  'Mantis-8M-FT': '20261224_124300',
  'Chronos-Bolt-base-FT': '20261224_124300',
  'Chronos-T5-small-FT': '20261229_202905',
  'Chronos-2-FT': '20261229_211941'}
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

def run_embedding_comparison(d_window, dataset_path, feature, embedding_methods, 
                           output_dir='results', random_state=42, 
                           visualization_method='tsne'):
    """
    Compare multiple embedding methods on the same dataset visually.
    
    Parameters:
    -----------
    dataset_path : str
        Path to the dataset file
    feature : str or int
        Name or index of the target column
    embedding_methods : list of str
        List of embedding methods to compare
    output_dir : str, default='results'
        Directory to save results
    random_state : int, default=42
        Random seed for reproducibility
    visualization_method : str, default='tsne'
        Method for visualization: 'tsne', 'umap', or 'pca'
        
    Returns:
    --------
    dict
        Dictionary with embedding results
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    cases_window, ntl_window = calculate_window(ntl_data, cases, d_window,feature)
    class_names = list(feature_dict[feature].keys())
    class_ids = list(feature_dict[feature].values())
    
    # Split and normalize data
    X_train_norm = make_pivot(ntl_window, feature, 'train', d_window)
    X_val_norm = make_pivot(ntl_window, feature, 'val', d_window)
    X_test_norm = make_pivot(ntl_window, feature, 'test', d_window)
    
    y_train = cases_window.loc[X_train_norm.index, feature + '_class'].values
    y_val = cases_window.loc[X_val_norm.index, feature + '_class'].values
    y_test = cases_window.loc[X_test_norm.index, feature + '_class'].values

    y_train_labels = cases_window.loc[X_train_norm.index, feature].values
    y_val_labels = cases_window.loc[X_val_norm.index, feature].values
    y_test_labels = cases_window.loc[X_test_norm.index, feature].values
    
    # Prepare results dictionary
    results = {
        'dataset': feature + '_' + str(d_window),
        'embedding_results': {}
    }
    
    # Generate embeddings for all methods
    embeddings = {}
    
    for embed_method in embedding_methods:
        print(f"\nGenerating {embed_method} embedding...")
        
        try:
            if embed_method == 'No-embed':
                train_emb, val_emb, test_emb, embed_time = X_train_norm, X_val_norm, X_test_norm, 0
                
            elif '-FT' in embed_method:
                start_time = time.time()
                embed_name = embed_method.split('-FT')[0]
                path_checkpoints = f'ft_checkpoints/ft_checkpoints_Mantis_Chronos_{ft_checkpoints[embed_method]}'
                #os.makedirs(path_checkpoints, exist_ok=True)
                tag = f"{path_checkpoints}/{feature}_{d_window}_{embed_name}"
                namee = f'{dataset_path}_{embed_method}'
                if 'Mantis' in embed_method:
                    mantis = Mantis(embed_method, d_window, tag , device= device, target_len=512, classes = feature_dict[feature])
                    mantis.load_trainer(X_train_norm, y_train)
                    
                    train_emb = mantis.calculate_embedding(X_train_norm)
                    #val_emb = mantis.calculate_embedding(X_val_norm)
                    test_emb = mantis.calculate_embedding(X_test_norm)
                
                elif  embed_method == 'Chronos-2-FT':
                    chronos_checkpoint = 'amazon/'+ embed_method.lower()
                    model = chronos2_classifier_load_classifier(tag,
                                                                n_classes=len(feature_dict[feature]),
                                                                model_id=chronos_checkpoint,   # same base model as training
                                                                device=str(device))
                    train_emb, val_emb, test_emb = chronos2_classifier_embedding(model, X_train_norm, X_val_norm, X_test_norm, batch_size=64)
                    
                else: # Chronos1                
                    chronos_checkpoint = 'amazon/'+ embed_method.lower()
                    model = chronos_bolt_classifier_load_classifier(tag,
                                                                n_classes=len(feature_dict[feature]),
                                                                model_id=chronos_checkpoint,   # same base model as training
                                                                device=str(device))
                    train_emb = chronos_bolt_classifier_embedding(model, X_train_norm)
                    test_emb = chronos_bolt_classifier_embedding(model, X_test_norm)
                    
                embed_time = time.time() - start_time
            elif 'Mantis' in embed_method:
                # NOTE: this also matches 'TiViT+MantisV2'; make sure
                # run_embedding_experiment handles that name as intended.
                # (The dead `'pretrain' in embed_method` branch was removed.)
                train_emb, val_emb, test_emb, embed_time = run_embedding_experiment(
                                        X_train_norm, X_val_norm, X_test_norm, y_train, y_val, y_test, embed_method)
            else:     
                train_emb, val_emb, test_emb, embed_time = run_embedding_experiment(
                X_train_norm, X_val_norm, X_test_norm, y_train, y_val, y_test, embed_method
            )
            
            # Store embedding results
            results['embedding_results'][embed_method] = {
                'time': embed_time,
                'shape': train_emb.shape if hasattr(train_emb, 'shape') else None
            }
            
            # Add to embeddings dictionary for comparison
            embeddings[embed_method] = test_emb
            
        except Exception as e:
            print(f"Error with embedding method {embed_method}: {e}")
            results['embedding_results'][embed_method] = {
                'error': str(e)
            }
    
    # Create comparison visualization if we have embeddings
    if embeddings:
        print("\nCreating embedding comparison visualization...")
        fig = plot_embedding_comparison(
            embeddings, y_test, method=visualization_method,
            figsize=(15, 10 * (len(embeddings) + 1) // 2)
        )
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        viz_path = os.path.join(
            output_dir, 
            f"{os.path.basename(dataset_path)}_{timestamp}_embedding_comparison.png"
        )
        fig.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Visualization saved to {viz_path}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(output_dir, f"{os.path.basename(dataset_path)}_{timestamp}_embedding_results.json")
    
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nComparison complete! Results saved to {result_file}")
    return results

for d_window in [7, 14, 30]:
    for feature in ['event_type']:
        print(f"\nRunning embedding comparison for feature '{feature}' with window {d_window}...")
        run_embedding_comparison(
            d_window=d_window,
            dataset_path=feature + '_' + str(d_window),
            feature=feature,
            embedding_methods=embedding_methods,
            output_dir=output_dir,
            random_state=42,
            visualization_method='tsne'
        )