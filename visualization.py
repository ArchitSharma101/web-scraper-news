import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np

def create_static_plots(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for visualization")
        return []
        
    viz_paths = []
    os.makedirs('reports', exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    try:
        # Ensure required columns exist
        required_cols = ['cluster', 'sentiment', 'flesch']
        for col in required_cols:
            if col not in df_final.columns:
                df_final[col] = 0

        # Use a consistent color palette
        palette = sns.color_palette("husl", n_colors=df_final['cluster'].nunique())
        
        # Cluster distribution with improved styling
        sns.countplot(data=df_final, x='cluster', ax=axes[0,0], palette=palette)
        axes[0,0].set_title('Article Distribution by Cluster')
        axes[0,0].set_xlabel('Cluster Group')
        axes[0,0].set_ylabel('Number of Articles')
    except Exception as e:
        print(f"Error in initial plot setup: {str(e)}")
        return []
        
    try:

        # Sentiment histogram with better binning
        sns.histplot(data=df_final, x='sentiment', hue='cluster', ax=axes[0,1], 
                    palette=palette, bins=15, multiple="stack")
        axes[0,1].set_title('Sentiment Distribution by Cluster')
        axes[0,1].set_xlabel('Sentiment Score')
        axes[0,1].set_ylabel('Count')

        # Readability vs Sentiment with confidence intervals
        sns.scatterplot(data=df_final, x='flesch', y='sentiment', hue='cluster', 
                       ax=axes[1,0], palette=palette, alpha=0.6)
        axes[1,0].set_title('Readability vs Sentiment')
        axes[1,0].set_xlabel('Readability Score')
        axes[1,0].set_ylabel('Sentiment Score')

        # Topic distribution
        if 'dominant_topic' in df_final.columns:
            topic_counts = df_final['dominant_topic'].value_counts()
            topic_counts.plot(kind='bar', ax=axes[1,1])
            axes[1,1].set_title('Topic Distribution')
            axes[1,1].set_xlabel('Topic')
            axes[1,1].set_ylabel('Number of Articles')
        else:
            # POS tag distribution as fallback
            pos_cols = [col for col in df_final.columns if col.startswith('pos_')]
            if pos_cols:
                pos_sums = df_final[pos_cols].sum()
                pos_sums.plot(kind='bar', ax=axes[1,1])
                axes[1,1].set_title('POS Tag Frequencies')
            else:
                axes[1,1].set_title('No POS Tags Available')
                
        axes[1,1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    static_plot_path = 'reports/static_plots.png'
    plt.savefig(static_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    viz_paths.append(static_plot_path)
    
    return viz_paths

def create_wordcloud(df_final, cluster=None):
    if cluster is not None:
        text = ' '.join(df_final[df_final['cluster'] == cluster]['cleaned_text'].fillna(''))
        title = f'Word Cloud for Cluster {cluster}'
    else:
        text = ' '.join(df_final['cleaned_text'].fillna(''))
        title = 'Overall Word Cloud'

    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.savefig(f'reports/wordcloud_cluster_{cluster if cluster is not None else "all"}.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_interactive_dashboard(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for interactive dashboard")
        return
        
    # Cluster scatter plot with PCA
    X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.fillna(0))

    df_plot = df_final.copy()
    df_plot['pca_1'] = X_pca[:, 0]
    df_plot['pca_2'] = X_pca[:, 1]

    fig = px.scatter(df_plot, x='pca_1', y='pca_2', color='cluster',
                     hover_data=['url', 'polarity', 'flesch'],
                     title='PCA Clustering Visualization')
    fig.write_html('reports/interactive_pca.html')

    # Sentiment over time (if dates available)
    if 'date' in df_final.columns:
        fig2 = px.line(df_final, x='date', y='polarity', color='cluster',
                       title='Sentiment Trends Over Time')
        fig2.write_html('reports/sentiment_trends.html')

    # Feature correlation heatmap
    num_cols = df_final.select_dtypes(include=[np.number]).columns[:20]  # Limit for readability
    corr = df_final[num_cols].corr()
    fig3 = px.imshow(corr, title='Feature Correlation Heatmap')
    fig3.write_html('reports/correlation_heatmap.html')

def create_3d_visualization(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for 3D visualization")
        return
        
    X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X.fillna(0))

    df_plot = df_final.copy()
    df_plot['pca_1'] = X_pca[:, 0]
    df_plot['pca_2'] = X_pca[:, 1]
    df_plot['pca_3'] = X_pca[:, 2]

    fig = px.scatter_3d(df_plot, x='pca_1', y='pca_2', z='pca_3', color='cluster',
                        hover_data=['url', 'polarity'],
                        title='3D PCA Clustering')
    fig.write_html('reports/3d_pca.html')

def create_tsne_visualization(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for t-SNE visualization")
        return
        
    X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
    
    # Adjust perplexity based on dataset size
    n_samples = len(X)
    perplexity = min(30.0, n_samples / 3)  # Scale perplexity with dataset size
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    X_tsne = tsne.fit_transform(X.fillna(0))

    df_plot = df_final.copy()
    df_plot['tsne_1'] = X_tsne[:, 0]
    df_plot['tsne_2'] = X_tsne[:, 1]

    fig = px.scatter(df_plot, x='tsne_1', y='tsne_2', color='cluster',
                     hover_data=['url', 'polarity', 'flesch'],
                     title='t-SNE Clustering Visualization')
    fig.write_html('reports/tsne_visualization.html')
