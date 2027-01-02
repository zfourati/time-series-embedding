#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from matplotlib.lines import Line2D
import seaborn as sns
figsize=(20, 8)

#%%

def read_class_report(path):
    with open(path, "r") as f:
        lines = f.readlines()

    data = []

    for line in lines[2:]:
        parts = line.split()

        if len(parts) == 5:
            data.append(parts)

    class_report = pd.DataFrame(
        data,
        columns=["class", "precision", "recall", "f1-score", "support"]
    )

    class_report = class_report.set_index("class")

    for col in ["precision", "recall", "f1-score", "support"]:
        class_report[col] = pd.to_numeric(class_report[col])

    return class_report


df = pd.DataFrame()
paths = ['results_20261224_003037', 'results_20261224_124300', 'results_20261224_223558',
'results_20261225_144841', 'results_20261229_202905', 'results_20261229_211941',
'results_20270102_121126', 'results_20270102_130041']

for path in paths:
    df_path = pd.read_csv(f'results_experiment/{path}/all_results.csv')
    df_path['timestamp'] = path.split('results_')[1]
    df = pd.concat([df, df_path], ignore_index=True)
    
df = df[df['error'].isna()].copy()
df.drop_duplicates(subset=['feature','window','embedding','classifier'],inplace=True)

df_event = df[df['feature'] == 'event_type']
df_continent = df[df['feature'] == 'Continent']
#%%
def add_metrics(row):
    if '-FT' not in row['embedding'] :
        path = f'results_experiment/results_{row["timestamp"]}/event_type/data_{row["window"]}/data_{row["window"]}_{row["embedding"]}_{row["classifier"]}_classification_report.txt' 
    else :
        path =f'results_experiment/results_{row["timestamp"]}/event_type/data_{row["window"]}/data_{row["window"]}_{row["embedding"]}_classification_report_test.txt'
    class_report = read_class_report(path)
    for event, metric_row in class_report.iterrows():
        for column in class_report.columns:
            row[f'{event}_{column}'] = metric_row[column]
    return row


df_event = df_event.apply(lambda row: add_metrics(row),axis=1,result_type='expand')
df_event.to_csv('all_results_event_type.csv', index=False)

#%%
categories = {
    'baseline': ['No-embed'],
    'Dimensionality reduction Models': ['pca', 'lle', 'umap'],
    'Transformation-Based and Graph-Based Models': ['wavelet', 'fft',  'graph'],
    'Deep Learning-Based Models': ['autoencoder', 'nnclr_cnn', 'nnclr_lstm', 'TS2Vec'],
    'Foundation Models': [
         #'Mantis-8M', 'Mantis-8M-FT',
        'MantisV2', 'MantisV2-FT',
        'TiViT-CLIP-H14', 'TiViT+MantisV2',
        'Chronos-2', 'Chronos-2-FT'
    ],
   
}
embedding_colors = {'pca': (0.00392156862745098, 0.45098039215686275, 0.6980392156862745),
 'lle': (0.8705882352941177, 0.5607843137254902, 0.0196078431372549),
 'umap': (0.00784313725490196, 0.6196078431372549, 0.45098039215686275),
 'wavelet': (0.00392156862745098, 0.45098039215686275, 0.6980392156862745),
 'fft': (0.8705882352941177, 0.5607843137254902, 0.0196078431372549),
 'graph': (0.00784313725490196, 0.6196078431372549, 0.45098039215686275),
 'autoencoder': (0.00392156862745098, 0.45098039215686275, 0.6980392156862745),
 'nnclr_cnn': (0.8705882352941177, 0.5607843137254902, 0.0196078431372549),
 'nnclr_lstm': (0.00784313725490196, 0.6196078431372549, 0.45098039215686275),
 'TS2Vec': (0.8352941176470589, 0.3686274509803922, 0.0),
    'Mantis-8M':'saddlebrown', 'MantisPlus':sns.color_palette('colorblind', 10)[2],
                    'Mantis-Utica':sns.color_palette('colorblind', 10)[3], 'MantisV2':sns.color_palette('colorblind', 10)[0], 
                    'Chronos-2': sns.color_palette('colorblind', 10)[4],'Chronos-Bolt-base': sns.color_palette('colorblind', 10)[5],
                    'Chronos-T5-small': sns.color_palette('colorblind', 10)[6]}
all_embs = [e for embs in categories.values() for e in embs]

windows = [7, 14, 30]
x = np.arange(len(windows))
xlabels = [f'±{w}' for w in windows]

sns.set_theme(style='whitegrid', context='paper', font_scale=1.3)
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
        color = embedding_colors[e] if e in embedding_colors else palette[i % len(palette)]
        out[e] = dict(color=color,
                      marker=markers[j % len(markers)],
                      #ls='-')
                      ls='--' if e.endswith('-FT') else '-')
    return out
#%%
# Classification by continent
# Plot best accuracy per embedding and window half-width, and classifier heatmaps for each category
# df_best / pivot as in your code
df_best_continent = df_continent.groupby(['embedding', 'window'])['accuracy'].max().reset_index()
pivot_best_continent = df_best_continent.pivot(index='window', columns='embedding', values='accuracy')

# same y range in every figure so categories can be compared
plotted = [e for c, embs in categories.items() if c != 'baseline'
           for e in embs if e in pivot_best_continent.columns]
ylo = np.floor(pivot_best_continent[plotted].min().min() * 20) / 20 - 0.02
yhi = min(1.02, np.ceil(pivot_best_continent[plotted].max().max() * 20) / 20 + 0.01)
ref = pivot_best_continent['No-embed'] if 'No-embed' in pivot_best_continent.columns else None

df_continent_noft = df_continent[~df_continent['embedding'].str.contains('-FT')]
min_acc = df_continent_noft['accuracy'].min()
max_acc = df_continent_noft['accuracy'].max()
pivot_class_continent = (
        df_continent_noft[df_continent_noft['window'] == 14]
        .pivot_table(index='classifier', columns='embedding', values='accuracy'))


def plot_category(cat, embs, savepath=None):
    embs = [e for e in embs if e in pivot_best_continent.columns]
    st = style_for(embs)
    fig, ax = plt.subplots(1,1,figsize=(6.5, 3.8))
    if ref is not None:   # baseline as a reference line in every figure
        ax.plot(x, ref, color='0.4', ls=':', lw=1.8,
                label='No-embed (baseline)', zorder=2)
    for e in embs:
        ax.plot(x, pivot_best_continent[e], lw=2, ms=7, label=e, zorder=3, **st[e])
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.2, len(x) - 0.8)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel('Window half-width (days)')
    ax.set_ylabel('Best accuracy')
    ax.set_title(f"Best accuracy per embedding and window half-width")
    
    #ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9, title= cat.replace(' and ', '\nand '))
    handles, labels = ax.get_legend_handles_labels()
    blank = Line2D([], [], linestyle='none')
    import math

    def draw_legend(ncol):
        leg = fig.legend([blank] + handles, [f'{cat.replace("and Graph-Based", "and\nGraph-Based")}:'] + labels,
                         loc='upper center', bbox_to_anchor=(0.5, 0.0),
                         ncol=ncol, frameon=False, fontsize=10,
                         handlelength=2.5, columnspacing=1.2)
        leg.get_texts()[0].set_fontweight('bold')
        return leg

    n = len(labels) + 1
    leg = draw_legend(n)                  # try one line first
    rows = 1
    while leg.get_window_extent(fig.canvas.get_renderer()).width > fig.bbox.width and rows < n:
        leg.remove()
        rows += 1
        leg = draw_legend(math.ceil(n / rows))
    #fig.suptitle(cat)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath+'_best_accuracy.png', bbox_inches='tight', dpi=300)   # vector PDF for LaTeX
    
    
    fig, ax = plt.subplots(1,1,figsize=(6.5, 3.8))
    embs_class = [e for e in embs if e in pivot_class_continent.columns and '-FT' not in e]
    embs_class.append('No-embed')
   
    sns.heatmap(pivot_class_continent[embs_class], cmap="viridis", annot=True, fmt=".2f", ax=ax,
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
    plot_category(cat, embs, savepath=f'0Report_plots/Continent_{cat}')
    #plt.show()
    
 #%%

d, c = df_event['disaster_recall'], df_event['conflict_recall']

df_best = (df_event.assign(mean_recall=(2 * d * c / (d + c)).fillna(0))  # 0 if both are 0
           .query('embedding in @all_embs')
           .sort_values(['mean_recall', 'accuracy'], ascending=False)    # accuracy breaks ties
           .drop_duplicates(subset=['window', 'embedding']))

metrics = {
           'conflict_recall': 'Conflict recall',
           'disaster_recall': 'Disaster recall',
           'mean_recall': 'Mean event recall'}

# one y range for all panels and all figures
values = df_best[list(metrics)]
ylo = np.floor(values.min().min() * 20) / 20 - 0.02
yhi = min(1.02, np.ceil(values.max().max() * 20) / 20 + 0.01)


def plot_category_metric(embs, column, ax):
    pivot = (df_best.pivot(index='window', columns='embedding', values=column)
             .reindex(windows))

    if 'No-embed' in pivot.columns:
        ax.plot(x, pivot['No-embed'], color='0.4', ls=':', lw=1.8,
                label='No-embed (baseline)', zorder=2)

    embs = [e for e in embs if e in pivot.columns]
    st = style_for(embs)
    for e in embs:
        ax.plot(x, pivot[e], lw=2, ms=7, label=e, zorder=3, **st[e])

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.2, len(x) - 0.8)
    ax.set_xlabel('Window half-width (days)')
    ax.set_title(metrics[column])


for cat, embs in categories.items():
    if cat == 'baseline':
        continue

    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, column in zip(axes, metrics):
        plot_category_metric(embs, column, ax)
    #axes[0].set_ylim(ylo, yhi)
    axes[0].set_ylabel('Score')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()

    blank = Line2D([], [], linestyle='none')
    leg = fig.legend([blank] + handles, [f'{cat}:'] + labels,
                     loc='upper center', bbox_to_anchor=(0.5, 0.0),
                     ncol=len(labels) + 1, frameon=False, fontsize=10,
                     handlelength=2.5, columnspacing=1.2)
    leg.get_texts()[0].set_fontweight('bold')
    fig.savefig(f'0Report_plots/{cat}_recall.png', bbox_inches='tight', dpi=300)
    plt.show()
#%%
# Classifier heatmaps for embedding per category 

d, c = df_event['disaster_recall'], df_event['conflict_recall']
df_event = df_event[(df_event['feature'] == 'event_type') & (~df_event['embedding'].str.contains('-FT'))]
df_event = df_event.assign(mean_recall=(2 * d * c / (d + c)).fillna(0))
min_acc = df_event['mean_recall'].min()
max_acc = df_event['mean_recall'].max()

for window in [7, 14, 30]:
    pivot = (
        df_event[df_event['window'] == window]
        .pivot_table(index='classifier', columns='embedding', values='mean_recall'))

    def plot_category_classifier(cat, embs, savepath=None):
        embs = [e for e in embs if e in pivot.columns and '-FT' not in e]
        embs.append('No-embed')
        #st = style_for(embs)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        sns.heatmap(pivot[embs], cmap="viridis", annot=True, fmt=".2f", ax=ax,
                        cbar_kws={"label": "Mean event recall"}, vmin=min_acc, vmax= max_acc)
        ax.set_title(f"Mean event recall per classifier and embedding (window = ±{window} days)")
        ax.set_xlabel(cat)
        ax.set_ylabel("Classifiers")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.setp(ax.get_yticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.tight_layout()
        if savepath:
            fig.savefig(savepath, bbox_inches='tight')   # vector PDF for LaTeX
        return fig

    for cat, embs in categories.items():
        if cat == 'baseline':
            continue
        name = cat.split()[0].lower().replace('/', ',')
        plot_category_classifier(cat, embs, savepath=f'0Report_plots/{cat}_classifier_window_{window}.png')
        plt.show()
# %%
