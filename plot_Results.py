#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
figsize=(20, 8)

#%%
df = pd.concat([pd.read_csv('results_20261224_003037/all_results.csv'),
                pd.read_csv('results_20261224_124300/all_results.csv'),
                pd.read_csv('results_20261224_223558/all_results.csv'),
                pd.read_csv('results_20261225_144841/all_results.csv'),
], ignore_index=True)
df = df[df['error'].isna()].copy()

#%%
categories = {
    'baseline': ['No-embed'],
    'Dimensionality reduction models': ['pca', 'lle', 'umap'],
    'Transformation-Based and Graph-Based methods': ['wavelet', 'fft',  'graph'],
    'Deep Learning-Based Methods': ['autoencoder', 'nnclr_cnn', 'nnclr_lstm', 'TS2Vec'],
    'Foundation models': [
        'TiViT-CLIP-H14', 'TiViT+MantisV2', 'Mantis-8M', 'Mantis-8M-FT',
        'MantisV2', 'MantisV2-FT',
         'Chronos-Bolt-base',  'Chronos-Bolt-base-FT'
    ],
   
}
palette = sns.color_palette('colorblind', 10)
markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
def style_for(embs):
    """A model and its fine-tuned version (-FT) share color and marker; FT is dashed."""
    #bases = list(dict.fromkeys(e.removesuffix('-FT') for e in embs))
    bases = list(dict.fromkeys(e for e in embs))
    out = {}
    for e in embs:
        i = bases.index(e.removesuffix('-FT'))
        j = bases.index(e)
        out[e] = dict(color=palette[i % len(palette)],
                      marker=markers[j % len(markers)],
                      #ls='-')
                      ls='--' if e.endswith('-FT') else '-')
    return out
sns.set_theme(style='whitegrid', context='paper', font_scale=1.3)

# df_best / pivot as in your code
df_best = (df[df['feature'] == 'event_type']
           .groupby(['embedding', 'window'])['accuracy'].max().reset_index())
pivot_best = df_best.pivot(index='window', columns='embedding', values='accuracy')

windows = list(pivot_best.index)
x = np.arange(len(windows))
xlabels = [f'±{w}' for w in windows]

# same y range in every figure so categories can be compared
plotted = [e for c, embs in categories.items() if c != 'baseline'
           for e in embs if e in pivot_best.columns]
ylo = np.floor(pivot_best[plotted].min().min() * 20) / 20 - 0.02
yhi = min(1.02, np.ceil(pivot_best[plotted].max().max() * 20) / 20 + 0.01)
ref = pivot_best['No-embed'] if 'No-embed' in pivot_best.columns else None

df_event = df[(df['feature'] == 'event_type') & (~df['embedding'].str.contains('-FT'))]
min_acc = df_event['accuracy'].min()
max_acc = df_event['accuracy'].max()
pivot_class = (
        df_event[df_event['window'] == 14]
        .pivot_table(index='classifier', columns='embedding', values='accuracy'))


def plot_category(cat, embs, savepath=None):
    embs = [e for e in embs if e in pivot_best.columns]
    st = style_for(embs)
    fig, ax = plt.subplots(1,1,figsize=(6.5, 3.8))
    if ref is not None:   # baseline as a reference line in every figure
        ax.plot(x, ref, color='0.4', ls=':', lw=1.8,
                label='No-embed (baseline)', zorder=2)
    for e in embs:
        ax.plot(x, pivot_best[e], lw=2, ms=7, label=e, zorder=3, **st[e])
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.2, len(x) - 0.8)
    ax.set_ylim(ylo, 1)
    ax.set_xlabel('Window half-width (days)')
    ax.set_ylabel('Best accuracy')
    ax.set_title(f"Best accuracy per embedding and window half-width")
    
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9, title= cat.replace(' and ', '\nand '))
    #fig.suptitle(cat)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath+'_best_accuracy.png', bbox_inches='tight', dpi=300)   # vector PDF for LaTeX
    
    
    fig, ax = plt.subplots(1,1,figsize=(6.5, 3.8))
    embs_class = [e for e in embs if e in pivot_class.columns and '-FT' not in e]
    embs_class.append('No-embed')
   
    sns.heatmap(pivot_class[embs_class], cmap="viridis", annot=True, fmt=".2f", ax=ax,
                    cbar_kws={"label": "accuracy"}, vmin=min_acc, vmax= max_acc)
    ax.set_title(f"Accuracy per classifier and embedding (window = ±14 days)")
    ax.set_xlabel(cat)
    ax.set_ylabel("Classifiers")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right", rotation_mode="anchor")    
    
    #fig.suptitle(cat)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath+'_classifier.png', bbox_inches='tight', dpi=300)   # vector PDF for LaTeX
   # return fig

for cat, embs in categories.items():
    if cat == 'baseline':
        continue
    name = cat.split()[0].lower().replace('/', ',')
    plot_category(cat, embs, savepath=f'0Report_plots/{cat}')
    #plt.show()
    
