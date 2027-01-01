"""
Time Series Embedding Methods.

This package provides various embedding techniques for time series data,
including statistical, transformation-based, topological, and neural methods.
"""

from .time_series_embeddings import (
    pca_embedding,
    lle_embedding,
    umap_embedding,
    wavelet_embedding,
    fft_embedding,
    AE_embedding,
    graph_embedding,
    tda_embedding
)

from .nnclr import (
    nnclr_cnn_embedding,
    nnclr_lstm_embedding
)

from .foundation_models import (mantis_embedding , chronos_embedding, chronos2_embedding
                                ,tivit_embedding,concat_embeddings, ts2vec_embedding)
from .chronos_bolt_classifier  import (chronos_bolt_classifier_fit_classifier, chronos_bolt_classifier_predict, 
                                       chronos_bolt_classifier_save_classifier, chronos_bolt_classifier_load_classifier, chronos_bolt_classifier_embedding)
from .chronos2_classifier import (chronos2_classifier_fit_classifier, chronos2_classifier_predict, 
                                  chronos2_classifier_save_classifier, chronos2_classifier_load_classifier, chronos2_classifier_embedding)
from .mantis_classifier import Mantis


__all__ = [
    'pca_embedding',
    'lle_embedding',
    'umap_embedding',
    'wavelet_embedding',
    'fft_embedding',
    'AE_embedding',
    'graph_embedding',
    'tda_embedding',
    'nnclr_cnn_embedding',
    'nnclr_lstm_embedding',
    'mantis_embedding',
    'chronos_embedding',
    'chronos2_embedding',
    'tivit_embedding',
    'concat_embeddings',
    'ts2vec_embedding',
    'chronos_bolt_classifier_fit_classifier',
    'chronos_bolt_classifier_predict',
    'chronos_bolt_classifier_save_classifier',
    'chronos_bolt_classifier_load_classifier',
    'chronos_bolt_classifier_embedding',
    'chronos2_classifier_fit_classifier',
    'chronos2_classifier_predict',
    'chronos2_classifier_save_classifier',
    'chronos2_classifier_load_classifier',
    'chronos2_classifier_embedding',
    'Mantis'
]