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
    
    try:
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Ensure required columns exist
        required_cols = ['cluster', 'sentiment', 'flesch']
        for col in required_cols:
            if col not in df_final.columns:
                df_final[col] = 0

        # Use a consistent color palette
        n_clusters = max(1, df_final['cluster'].nunique())
        palette = sns.color_palette("husl", n_colors=n_clusters)
        
        # 1. Cluster distribution
        try:
            sns.countplot(data=df_final, x='cluster', ax=axes[0,0], palette=palette)
            axes[0,0].set_title('Article Distribution by Cluster')
            axes[0,0].set_xlabel('Cluster Group')
            axes[0,0].set_ylabel('Number of Articles')
        except Exception as e:
            print(f"Error in cluster distribution plot: {str(e)}")
            axes[0,0].text(0.5, 0.5, 'Plot generation failed', ha='center', va='center')

        # 2. Sentiment histogram
        try:
            sns.histplot(data=df_final, x='sentiment', hue='cluster', ax=axes[0,1], 
                        palette=palette, bins=15, multiple="stack")
            axes[0,1].set_title('Sentiment Distribution by Cluster')
            axes[0,1].set_xlabel('Sentiment Score')
            axes[0,1].set_ylabel('Count')
        except Exception as e:
            print(f"Error in sentiment histogram: {str(e)}")
            axes[0,1].text(0.5, 0.5, 'Plot generation failed', ha='center', va='center')

        # 3. Readability vs Sentiment
        try:
            sns.scatterplot(data=df_final, x='flesch', y='sentiment', hue='cluster', 
                           ax=axes[1,0], palette=palette, alpha=0.6)
            axes[1,0].set_title('Readability vs Sentiment')
            axes[1,0].set_xlabel('Readability Score')
            axes[1,0].set_ylabel('Sentiment Score')
        except Exception as e:
            print(f"Error in readability scatter plot: {str(e)}")
            axes[1,0].text(0.5, 0.5, 'Plot generation failed', ha='center', va='center')

        # 4. Topic or POS distribution
        try:
            if 'dominant_topic' in df_final.columns:
                topic_counts = df_final['dominant_topic'].value_counts()
                topic_counts.plot(kind='bar', ax=axes[1,1])
                axes[1,1].set_title('Topic Distribution')
                axes[1,1].set_xlabel('Topic')
                axes[1,1].set_ylabel('Number of Articles')
            else:
                pos_cols = [col for col in df_final.columns if col.startswith('pos_')]
                if pos_cols:
                    pos_sums = df_final[pos_cols].sum()
                    pos_sums.plot(kind='bar', ax=axes[1,1])
                    axes[1,1].set_title('POS Tag Frequencies')
                else:
                    axes[1,1].text(0.5, 0.5, 'No topic or POS data available', 
                                 ha='center', va='center')
            axes[1,1].tick_params(axis='x', rotation=45)
        except Exception as e:
            print(f"Error in topic/POS plot: {str(e)}")
            axes[1,1].text(0.5, 0.5, 'Plot generation failed', ha='center', va='center')

        # Adjust layout and save
        plt.tight_layout()
        static_plot_path = 'reports/static_plots.png'
        plt.savefig(static_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        viz_paths.append(static_plot_path)
        
        return viz_paths
    except Exception as e:
        print(f"Error in visualization: {str(e)}")
        return []

def create_wordcloud(df_final, cluster=None):
    if cluster is not None:
        text = ' '.join(df_final[df_final['cluster'] == cluster]['cleaned_text'].fillna(''))
        title = f'Word Cloud for Cluster {cluster}'
    else:
        text = ' '.join(df_final['cleaned_text'].fillna(''))
        title = 'Overall Word Cloud'

    try:
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title)
        
        output_path = f'reports/wordcloud_cluster_{cluster if cluster is not None else "all"}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        return output_path
    except Exception as e:
        print(f"Error creating word cloud: {str(e)}")
        return None

def create_interactive_dashboard(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for interactive dashboard")
        return
        
    try:
        os.makedirs('reports', exist_ok=True)
        
        # Prepare data
        X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
        
        # PCA transformation
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X.fillna(0))

        df_plot = df_final.copy()
        df_plot['pca_1'] = X_pca[:, 0]
        df_plot['pca_2'] = X_pca[:, 1]

        # Create PCA plot
        fig = px.scatter(df_plot, x='pca_1', y='pca_2', color='cluster',
                        hover_data=['url', 'sentiment', 'flesch'],
                        title='PCA Clustering Visualization',
                        labels={'pca_1': 'First Principal Component',
                               'pca_2': 'Second Principal Component'})
                               
        fig.update_traces(marker=dict(size=10, opacity=0.7))
        fig.write_html('reports/interactive_pca.html')

        # Create sentiment trends if date is available
        if 'date' in df_final.columns:
            fig2 = px.line(df_plot, x='date', y='sentiment', color='cluster',
                          title='Sentiment Trends Over Time')
            fig2.write_html('reports/sentiment_trends.html')

        # Create correlation heatmap
        num_cols = df_final.select_dtypes(include=[np.number]).columns[:20]
        corr = df_final[num_cols].corr()
        fig3 = px.imshow(corr, title='Feature Correlation Heatmap',
                        labels=dict(color="Correlation"))
        fig3.write_html('reports/correlation_heatmap.html')
        
    except Exception as e:
        print(f"Error in interactive visualization: {str(e)}")

def create_3d_visualization(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for 3D visualization")
        return
        
    try:
        os.makedirs('reports', exist_ok=True)
        
        # Prepare data
        X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
        
        # PCA transformation
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X.fillna(0))

        df_plot = df_final.copy()
        df_plot['pca_1'] = X_pca[:, 0]
        df_plot['pca_2'] = X_pca[:, 1]
        df_plot['pca_3'] = X_pca[:, 2]

        # Create 3D scatter plot
        fig = px.scatter_3d(
            df_plot, 
            x='pca_1', 
            y='pca_2', 
            z='pca_3',
            color='cluster',
            hover_data=['url', 'sentiment'],
            title='3D PCA Clustering',
            labels={'pca_1': 'PC1', 'pca_2': 'PC2', 'pca_3': 'PC3'}
        )
        
        # Update marker properties
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        
        # Update layout
        fig.update_layout(
            scene = dict(
                xaxis_title='First Principal Component',
                yaxis_title='Second Principal Component',
                zaxis_title='Third Principal Component'
            )
        )
        
        fig.write_html('reports/3d_pca.html')
        
    except Exception as e:
        print(f"Error in 3D visualization: {str(e)}")

def create_tsne_visualization(df_final):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for t-SNE visualization")
        return
        
    try:
        os.makedirs('reports', exist_ok=True)
        
        # Prepare data
        X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
        
        # Calculate perplexity based on dataset size
        n_samples = len(X)
        perplexity = min(30.0, n_samples / 3)  # Scale perplexity with dataset size
        
        # t-SNE transformation
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        X_tsne = tsne.fit_transform(X.fillna(0))

        df_plot = df_final.copy()
        df_plot['tsne_1'] = X_tsne[:, 0]
        df_plot['tsne_2'] = X_tsne[:, 1]

        # Create t-SNE plot
        fig = px.scatter(
            df_plot, 
            x='tsne_1', 
            y='tsne_2',
            color='cluster',
            hover_data=['url', 'sentiment', 'flesch'],
            title=f't-SNE Clustering Visualization (perplexity={perplexity:.1f})',
            labels={'tsne_1': 't-SNE Component 1', 'tsne_2': 't-SNE Component 2'}
        )
        
        # Update marker properties
        fig.update_traces(marker=dict(size=10, opacity=0.7))
        
        # Update layout
        fig.update_layout(
            xaxis_title='First t-SNE Component',
            yaxis_title='Second t-SNE Component'
        )
        
        fig.write_html('reports/tsne_visualization.html')
        
    except Exception as e:
        print(f"Error in t-SNE visualization: {str(e)}")