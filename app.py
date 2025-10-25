from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import os
from config import API_KEY
from data_collection import get_news_urls
from preprocessing import extract_features
from modeling import perform_clustering, prepare_ml_data, detect_anomalies
from analytics import perform_topic_modeling, advanced_sentiment_analysis
from visualization_new import create_static_plots, create_interactive_dashboard, create_3d_visualization, create_tsne_visualization, create_wordcloud
from reporting import save_to_database, generate_html_report, generate_pdf_report
from data_storage import load_from_sqlite
import threading
import time

app = Flask(__name__)

# Global variables for status and results
pipeline_status = {'step': 'idle', 'progress': 0, 'log': []}
results = {'urls': [], 'df': None, 'clustered_df': None, 'analytics': {}, 'viz_paths': [], 'report_paths': []}
pipeline_completed = False

def log_message(msg):
    # Truncate long messages for display
    if len(msg) > 100:
        msg = msg[:97] + "..."
    pipeline_status['log'].append(msg)
    print(msg)

def run_data_collection(keywords, results_per_keyword, only_credible):
    pipeline_status['step'] = 'data_collection'
    pipeline_status['progress'] = 10
    log_message("Starting data collection...")

    try:
        urls = get_news_urls(keywords, results_per_keyword, only_credible)
        results['urls'] = urls
        pipeline_status['progress'] = 20
        log_message(f"Collected {len(urls)} URLs")
        if len(urls) == 0:
            log_message("Warning: No URLs collected. Check API key and network connection.")
    except Exception as e:
        log_message(f"Error in data collection: {str(e)}")
        results['urls'] = []

def run_preprocessing(max_articles=50):
    pipeline_status['step'] = 'preprocessing'
    pipeline_status['progress'] = 30
    log_message("Starting preprocessing...")
    try:
        from newspaper import Article
    except ImportError:
        log_message("Newspaper library not available, skipping article fetching")
        Article = None

    articles = []
    urls_to_process = results['urls'][:max_articles] if results['urls'] else []

    if not urls_to_process:
        # Mock data if no URLs collected
        log_message("No URLs collected, using mock data for demonstration")
        mock_articles = [
            {'url': 'https://example.com/ai-news-1', 'text': 'Artificial Intelligence is transforming industries worldwide. Companies are adopting AI for automation and decision-making.'},
            {'url': 'https://example.com/ai-news-2', 'text': 'Machine learning models are becoming more accurate with larger datasets. Sentiment analysis shows positive outlook.'},
            {'url': 'https://example.com/ai-news-3', 'text': 'AI ethics and safety are key concerns. Regulations are being developed to ensure responsible AI deployment.'},
            {'url': 'https://example.com/ai-news-4', 'text': 'Deep learning techniques enable advanced analytics. Clustering algorithms help identify patterns in data.'},
            {'url': 'https://example.com/ai-news-5', 'text': 'Natural language processing improves text analysis. Topic modeling reveals key themes in news articles.'}
        ]
        articles = mock_articles
        urls_to_process = [a['url'] for a in mock_articles]

    success_count = 0
    error_count = 0
    for i, url in enumerate(urls_to_process):
        try:
            if Article and not url.startswith('https://example.com'):
                article = Article(url)
                article.download()
                article.parse()
                text = article.text
                if text.strip():
                    articles.append({'url': url, 'text': text})
                    success_count += 1
                    log_message(f"Article {i+1}/{len(urls_to_process)}: {len(text)} chars from {url.split('/')[-1]}")
                else:
                    error_count += 1
                    log_message(f"Empty text for {url.split('/')[-1]}, skipping")
            else:
                text = next((a['text'] for a in articles if a['url'] == url), "Mock text for " + url)
                articles.append({'url': url, 'text': text})
                success_count += 1
                log_message(f"Mock article {i+1}/{len(urls_to_process)}: {len(text)} chars")
        except Exception as e:
            error_count += 1
            log_message(f"Error fetching {url.split('/')[-1]}: {str(e)[:50]}...")

    df = pd.DataFrame(articles)
    log_message(f"Processed {len(df)} articles ({success_count} success, {error_count} errors)")
    if not df.empty:
        try:
            df_final = extract_features(df)
            if not df_final.empty:
                results['df'] = df_final
                pipeline_status['progress'] = 50
                log_message(f"Features extracted: {df_final.shape[1]} features for {len(df_final)} articles")
            else:
                log_message("Feature extraction failed, no features extracted")
        except Exception as e:
            log_message(f"Error in feature extraction: {str(e)[:50]}...")
    else:
        log_message("No articles processed, skipping feature extraction")

def run_modeling(n_clusters):
    pipeline_status['step'] = 'modeling'
    pipeline_status['progress'] = 60
    log_message("Starting modeling...")
    if results['df'] is not None and not results['df'].empty:
        try:
            clustered_df, silhouette, db_score = perform_clustering(results['df'], n_clusters)
            clustered_df = detect_anomalies(clustered_df)
            results['clustered_df'] = clustered_df
            results['analytics'] = results.get('analytics', {})
            results['analytics']['silhouette_score'] = silhouette
            results['analytics']['db_score'] = db_score
            pipeline_status['progress'] = 70
            log_message(f"Clustering completed: {n_clusters} clusters, silhouette={silhouette:.3f}")
        except Exception as e:
            log_message(f"Error in modeling: {str(e)[:50]}...")
    else:
        log_message("No data available for modeling, skipping")

def run_analytics(n_topics=5):
    pipeline_status['step'] = 'analytics'
    pipeline_status['progress'] = 80
    log_message("Starting analytics...")
    analytics = {}
    # Prefer to run analytics on the clustered dataframe (so visualizations have sentiment and topic columns)
    input_df = None
    if results.get('clustered_df') is not None and not results['clustered_df'].empty:
        input_df = results['clustered_df']
    elif results.get('df') is not None and not results['df'].empty:
        input_df = results['df']

    if input_df is not None:
        try:
            # Run topic modeling and sentiment analysis on the input dataframe
            df_topics, topics, model = perform_topic_modeling(input_df.copy(), n_topics)
            df_with_sentiment = advanced_sentiment_analysis(df_topics.copy())

            # Ensure results['clustered_df'] contains the new columns (merge by URL if necessary)
            if results.get('clustered_df') is not None and not results['clustered_df'].empty:
                # Merge sentiment and topic columns back into clustered_df on 'url'
                merge_cols = [c for c in df_with_sentiment.columns if c not in results['clustered_df'].columns or c in ['sentiment','vader_compound','textblob_polarity','dominant_topic']]
                cols_to_merge = ['url'] + [c for c in ['sentiment','vader_compound','textblob_polarity','dominant_topic'] if c in df_with_sentiment.columns]
                merged = results['clustered_df'].merge(df_with_sentiment[cols_to_merge], on='url', how='left')
                results['clustered_df'] = merged
            else:
                results['clustered_df'] = df_with_sentiment

            # Normalize topics structure for the frontend: map topic name -> list of top words
            try:
                topics_display = {}
                for tname, tinfo in (topics or {}).items():
                    if isinstance(tinfo, dict) and 'words' in tinfo:
                        topics_display[tname] = tinfo['words']
                    elif isinstance(tinfo, (list, tuple)):
                        topics_display[tname] = list(tinfo)
                    else:
                        topics_display[tname] = [str(tinfo)]
                analytics['topics'] = topics_display
            except Exception:
                analytics['topics'] = {}
            # Sentiment summary
            if 'vader_compound' in df_with_sentiment.columns and 'textblob_polarity' in df_with_sentiment.columns:
                analytics['sentiment_summary'] = df_with_sentiment[['vader_compound', 'textblob_polarity']].describe().to_dict()
            else:
                analytics['sentiment_summary'] = {}

            # Add summary stats
            analytics['total_articles'] = len(results['clustered_df']) if results.get('clustered_df') is not None else len(input_df)

            # Calculate sentiment score (use 'sentiment' column if available)
            if 'sentiment' in df_with_sentiment.columns:
                avg_sentiment = df_with_sentiment['sentiment'].mean()
            elif 'vader_compound' in df_with_sentiment.columns:
                avg_sentiment = df_with_sentiment['vader_compound'].mean()
            else:
                avg_sentiment = 0.0
            analytics['sentiment_score'] = ((avg_sentiment + 1) / 2) * 10  # Scale -1,1 to 0-10

            # Extract top keywords from the (possibly merged) clustered dataframe
            if 'cleaned_text' in results['clustered_df'].columns:
                from collections import Counter
                import re
                all_text = ' '.join(results['clustered_df']['cleaned_text'].fillna(''))
                words = re.findall(r'\b\w+\b', all_text.lower())
                stop_words = {'said', 'says', 'would', 'could', 'also', 'like', 'new', 'one', 'two', 'first', 'last'}
                word_counts = Counter(word for word in words if len(word) > 2 and not word.isnumeric() and word not in stop_words)
                top_words = word_counts.most_common(5)
                analytics['top_keyword'] = top_words[0][0] if top_words else 'N/A'
                analytics['top_keywords'] = [word for word, count in top_words]
            else:
                analytics['top_keyword'] = 'N/A'
                analytics['top_keywords'] = []

            # Generate insights
            insights = []
            if avg_sentiment > 0.2:
                insights.append(f"Overall positive sentiment in articles (score: {analytics['sentiment_score']:.1f}/10)")
            elif avg_sentiment < -0.2:
                insights.append(f"Overall negative sentiment in articles (score: {analytics['sentiment_score']:.1f}/10)")
            else:
                insights.append(f"Neutral sentiment in articles (score: {analytics['sentiment_score']:.1f}/10)")

            if 'cluster' in results['clustered_df'].columns:
                cluster_sizes = results['clustered_df']['cluster'].value_counts()
                main_cluster = cluster_sizes.index[0]
                if cluster_sizes[main_cluster] > len(results['clustered_df']) * 0.5:
                    insights.append(f"Strong thematic focus in cluster {main_cluster}")
                else:
                    insights.append("Diverse range of topics across articles")

            if 'top_keywords' in analytics:
                insights.append(f"Frequently discussed topics: {', '.join(analytics['top_keywords'])}")

            if 'flesch' in results['clustered_df'].columns:
                avg_readability = results['clustered_df']['flesch'].mean()
                if avg_readability > 60:
                    insights.append("Articles are generally accessible to a broad audience")
                elif avg_readability < 30:
                    insights.append("Articles tend to be technical or academic in nature")
                else:
                    insights.append("Articles have moderate complexity level")

            analytics['insights'] = insights
            # Add cluster and topic counts for frontend display
            try:
                if 'cluster' in results['clustered_df'].columns:
                    analytics['cluster_counts'] = results['clustered_df']['cluster'].value_counts().to_dict()
                else:
                    analytics['cluster_counts'] = {}
            except Exception:
                analytics['cluster_counts'] = {}

            try:
                if 'dominant_topic' in results['clustered_df'].columns:
                    analytics['topic_counts'] = results['clustered_df']['dominant_topic'].value_counts().to_dict()
                else:
                    analytics['topic_counts'] = {}
            except Exception:
                analytics['topic_counts'] = {}
            log_message(f"Analytics completed: {n_topics} topics, {analytics['total_articles']} articles")
        except Exception as e:
            log_message(f"Error in analytics: {str(e)[:200]}")
            analytics['topics'] = {}
            analytics['sentiment_summary'] = {}
            analytics['total_articles'] = 0
            analytics['sentiment_score'] = 0
            analytics['top_keyword'] = 'N/A'
            analytics['insights'] = ['Analysis failed']
    else:
        analytics['topics'] = {}
        analytics['sentiment_summary'] = {}
        analytics['total_articles'] = 0
        analytics['sentiment_score'] = 0
        analytics['top_keyword'] = 'N/A'
        analytics['insights'] = ['No data available for analysis']
    results['analytics'] = analytics
    pipeline_status['progress'] = 90
    log_message("Analytics completed")

def run_visualization(viz_type='pca', wordcloud_type='none'):
    pipeline_status['step'] = 'visualization'
    log_message("Starting visualization...")
    
    # Create reports directory if it doesn't exist
    os.makedirs('reports', exist_ok=True)
    
    if results['clustered_df'] is not None and not results['clustered_df'].empty:
        try:
            # Debug dump: write a short summary of the dataframe used for visualization
            try:
                debug_lines = []
                df = results['clustered_df']
                debug_lines.append(f"Rows: {len(df)}")
                debug_lines.append(f"Columns: {', '.join(df.columns.tolist())}")
                # head
                debug_lines.append('\n=== HEAD (first 10 rows) ===')
                debug_lines.append(df.head(10).to_csv(index=False))
                # value counts for cluster and dominant_topic
                if 'cluster' in df.columns:
                    debug_lines.append('\n=== cluster value_counts ===')
                    debug_lines.append(str(df['cluster'].value_counts()))
                if 'dominant_topic' in df.columns:
                    debug_lines.append('\n=== dominant_topic value_counts ===')
                    debug_lines.append(str(df['dominant_topic'].value_counts()))
                # sentiment summary
                if 'sentiment' in df.columns or 'vader_compound' in df.columns:
                    sname = 'sentiment' if 'sentiment' in df.columns else 'vader_compound'
                    debug_lines.append(f"\n=== {sname} stats ===")
                    try:
                        debug_lines.append(str(df[sname].describe()))
                    except Exception:
                        debug_lines.append('Could not describe sentiment column')

                with open('reports/debug_summary.txt', 'w') as f:
                    f.write('\n'.join(debug_lines))
            except Exception as e:
                log_message(f"Failed to write debug summary: {str(e)[:200]}")

            # Create static plots (always)
            viz_paths = create_static_plots(results['clustered_df'])

            # Interactive visualizations based on viz_type
            # viz_type: 'pca', 'tsne', 'both'
            if viz_type in ('pca', 'both'):
                try:
                    create_interactive_dashboard(results['clustered_df'])
                    viz_paths.append('reports/interactive_pca.html')
                except Exception as e:
                    log_message(f"Failed to create PCA interactive visualization: {str(e)[:200]}")

            if viz_type in ('tsne', 'both'):
                try:
                    create_tsne_visualization(results['clustered_df'])
                    viz_paths.append('reports/tsne_visualization.html')
                except Exception as e:
                    log_message(f"Failed to create t-SNE visualization: {str(e)[:200]}")

            # 3D visualization is optional - include when 'both' to give richer output
            if viz_type == 'both':
                try:
                    create_3d_visualization(results['clustered_df'])
                    viz_paths.append('reports/3d_pca.html')
                except Exception as e:
                    log_message(f"Failed to create 3D visualization: {str(e)[:200]}")

            # Wordcloud generation
            if wordcloud_type == 'overall':
                try:
                    wc = create_wordcloud(results['clustered_df'], cluster=None)
                    if wc:
                        viz_paths.append(wc)
                except Exception as e:
                    log_message(f"Failed to create overall wordcloud: {str(e)[:200]}")
            elif wordcloud_type == 'per_cluster':
                try:
                    clusters = results['clustered_df']['cluster'].unique() if 'cluster' in results['clustered_df'].columns else []
                    for c in clusters:
                        try:
                            wc = create_wordcloud(results['clustered_df'], cluster=c)
                            if wc:
                                viz_paths.append(wc)
                        except Exception:
                            continue
                except Exception as e:
                    log_message(f"Failed to create per-cluster wordclouds: {str(e)[:200]}")
            
            results['viz_paths'] = viz_paths
            log_message(f"Created {len(viz_paths)} visualization plots")
        except Exception as e:
            log_message(f"Error in visualization: {str(e)}")
            results['viz_paths'] = []
    else:
        results['viz_paths'] = []
        log_message("No data available for visualization")
    log_message("Visualization completed")

def run_reporting():
    global pipeline_completed
    pipeline_status['step'] = 'reporting'
    log_message("Starting reporting...")
    
    try:
        if results['clustered_df'] is not None and not results['clustered_df'].empty:
            # Create necessary directories
            os.makedirs('data', exist_ok=True)
            os.makedirs('reports', exist_ok=True)
            
            # Save to database
            save_to_database(results['clustered_df'], 'data/news_analytics.db')
            
            # Generate reports
            report_paths = []
            
            # Generate HTML report
            html_report = generate_html_report(results['clustered_df'], results['analytics'])
            if html_report:
                report_paths.append(html_report)
            
            results['report_paths'] = report_paths
            log_message(f"Reports saved: DB and {len(report_paths)} HTML reports")
        else:
            results['report_paths'] = []
            log_message("No clustered data, skipping database save")
            
    except Exception as e:
        log_message(f"Error in reporting: {str(e)}")
        results['report_paths'] = []
    finally:
        # Always mark as completed, even with errors
        pipeline_status['progress'] = 100
        log_message("Reporting completed")
        pipeline_status['step'] = 'completed'
        pipeline_completed = True

@app.route('/')
def index():
    return render_template('index.html')

from validation import validate_pipeline_params, normalize_params

@app.route('/validate_params', methods=['POST'])
def validate_params():
    """Validate parameters without running the pipeline."""
    params = request.json
    is_valid, errors = validate_pipeline_params(params)
    return jsonify({
        'valid': is_valid,
        'errors': errors if not is_valid else {},
        'normalized_params': normalize_params(params) if is_valid else None
    })

@app.route('/run_step', methods=['POST'])
def run_step():
    data = request.json
    step = data.get('step')
    params = data.get('params', {})

    # Validate parameters first
    is_valid, errors = validate_pipeline_params(params)
    if not is_valid:
        return jsonify({
            'status': 'error',
            'message': 'Invalid parameters',
            'errors': errors
        }), 400

    # Normalize parameters
    params = normalize_params(params)

    def run_in_thread():
        try:
            if step == 'data_collection':
                run_data_collection(params.get('keywords', ['artificial intelligence']), params.get('results_per_keyword', 10), params.get('only_credible', True))
            elif step == 'preprocessing':
                run_preprocessing(params.get('max_articles', 50))
            elif step == 'modeling':
                run_modeling(params.get('n_clusters', 2))
            elif step == 'analytics':
                run_analytics(params.get('n_topics', 5))
            elif step == 'visualization':
                run_visualization(params.get('viz_type', 'pca'), params.get('wordcloud_type', 'none'))
            elif step == 'reporting':
                run_reporting()
            elif step == 'full_pipeline':
                keywords = params.get('keywords', ['artificial intelligence'])
                results_per_keyword = params.get('results_per_keyword', 10)
                only_credible = params.get('only_credible', True)
                max_articles = params.get('max_articles', 50)
                n_topics = params.get('n_topics', 5)
                n_clusters = params.get('n_clusters', 2)
                language = params.get('language', 'en')
                date_range = params.get('date_range', 7)
                include_images = params.get('include_images', False)

                run_data_collection(keywords, results_per_keyword, only_credible)
                run_preprocessing(max_articles)
                run_modeling(n_clusters)
                run_analytics(n_topics)
                run_visualization(params.get('viz_type', 'pca'), params.get('wordcloud_type', 'none'))
                run_reporting()
        except Exception as e:
            log_message(f"Error in {step}: {str(e)}")
            pipeline_status['step'] = 'error'

    threading.Thread(target=run_in_thread).start()
    return jsonify({'status': 'started'})

@app.route('/status')
def status():
    return jsonify(pipeline_status)

@app.route('/get_data')
def get_data():
    # Prefer clustered_df (contains clustering, sentiment, topics) for frontend preview
    source_df = None
    if results.get('clustered_df') is not None and not results['clustered_df'].empty:
        source_df = results['clustered_df']
    elif results.get('df') is not None:
        source_df = results['df']

    if source_df is not None:
        # Limit to first 100 rows to reduce lag
        limited_df = source_df.head(100)
        
        # Ensure sentiment column exists (keep numeric -1..1 where possible, but frontend formats to 0-10)
        if 'sentiment' not in limited_df.columns and 'vader_compound' in limited_df.columns:
            limited_df['sentiment'] = limited_df['vader_compound']
        elif 'sentiment' not in limited_df.columns:
            limited_df['sentiment'] = 0.0
            
        # Format the data for display
        formatted_data = []
        for _, row in limited_df.iterrows():
            # Format sentiment to 0-10 scale for display if it's in -1..1 range
            raw_sent = row.get('sentiment', 0.0)
            try:
                raw_val = float(raw_sent)
            except Exception:
                raw_val = 0.0
            display_sent = round(((raw_val + 1) / 2) * 10, 1)
            formatted_row = {
                'url': row.get('url', 'N/A'),
                'cleaned_text': (row.get('cleaned_text', '')[:100] + '...') if row.get('cleaned_text') else 'N/A',
                'sentiment': f"{display_sent:.1f}/10",
                'cluster': str(row.get('cluster', 'N/A'))
            }
            formatted_data.append(formatted_row)
            
        return jsonify(formatted_data)
    else:
        return jsonify({'error': 'No data available'})

@app.route('/get_analytics')
def get_analytics():
    if not pipeline_completed:
        return jsonify({'error': 'Pipeline not completed. Please run the full pipeline first.'}), 403
    return jsonify(results['analytics'])

@app.route('/get_charts')
def get_charts():
    if not pipeline_completed:
        return jsonify({'error': 'Pipeline not completed. Please run the full pipeline first.'}), 403
    if not results['viz_paths']:
        return jsonify({'error': 'No visualizations available'}), 404
    # Convert internal file paths to download URLs that the frontend can request
    def _to_download_path(p):
        # Ensure no leading ./ or leading slash issues
        rel = p.lstrip('./')
        return f'/download/{rel}'

    static_plots = [_to_download_path(p) for p in results['viz_paths'] if p.endswith('.png')]
    interactive_plots = [_to_download_path(p) for p in results['viz_paths'] if p.endswith('.html')]

    return jsonify({
        'static_plots': static_plots,
        'interactive_plots': interactive_plots
    })

@app.route('/export_report', methods=['POST'])
def export_report():
    if not pipeline_completed:
        return jsonify({'error': 'Pipeline not completed. Please run the full pipeline first.'}), 403
    try:
        data = request.get_json()
        format_type = data.get('format', 'html')
        
        # Create exports directory if it doesn't exist
        os.makedirs('exports', exist_ok=True)
        
        if format_type == 'pdf':
            report_path = generate_pdf_report(results['clustered_df'], results['analytics'])
        elif format_type == 'csv':
            csv_path = 'exports/news_data.csv'
            results['clustered_df'].to_csv(csv_path, index=False)
            report_path = csv_path
        elif format_type == 'json':
            json_path = 'exports/news_data.json'
            results['clustered_df'].to_json(json_path, orient='records')
            report_path = json_path
        else:
            report_path = generate_html_report(results['clustered_df'], results['analytics'])
        
        # Convert to relative URL for download
        relative_path = os.path.relpath(report_path, start=os.getcwd())
        download_url = f'/download/{relative_path}'
        
        return jsonify({'success': True, 'path': download_url})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/reports')
def reports():
    return render_template('reports.html')

@app.route('/download/<path:filename>')
def download_file(filename):
    try:
        # Normalize and secure the requested filename
        rel = os.path.normpath(filename)

        # Prevent directory traversal
        if '..' in rel.split(os.sep):
            return jsonify({'error': 'Invalid path'}), 400

        # Candidate search: if the client supplied a path, try it first; otherwise, search allowed dirs
        cwd = os.getcwd()
        allowed_dirs = ['reports', 'exports', 'data']

        candidates = []

        # If the client provided a path like 'reports/foo.png', try it directly
        candidates.append(os.path.join(cwd, rel))

        # If just a basename was provided, look in allowed directories
        base_name = os.path.basename(rel)
        for d in allowed_dirs:
            candidates.append(os.path.join(cwd, d, rel))
            candidates.append(os.path.join(cwd, d, base_name))

        # Also try rel relative to cwd
        candidates.append(os.path.join(cwd, base_name))

        # Find the first existing candidate
        abs_path = None
        for c in candidates:
            try:
                if os.path.exists(c):
                    abs_path = os.path.abspath(c)
                    break
            except Exception:
                continue

        if not abs_path:
            return jsonify({'error': 'File not found'}), 404

        # Ensure the found file is inside one of the allowed directories
        allowed = False
        for d in allowed_dirs:
            base_dir = os.path.abspath(os.path.join(cwd, d))
            try:
                if os.path.commonpath([abs_path, base_dir]) == base_dir:
                    allowed = True
                    break
            except Exception:
                continue

        if not allowed:
            return jsonify({'error': 'Access denied'}), 403

        directory = os.path.dirname(abs_path)
        base_name = os.path.basename(abs_path)

        # Set the appropriate MIME type
        mime_types = {
            '.html': 'text/html',
            '.pdf': 'application/pdf',
            '.csv': 'text/csv',
            '.json': 'application/json',
            '.db': 'application/x-sqlite3',
            '.png': 'image/png'
        }
        extension = os.path.splitext(base_name)[1]
        mime_type = mime_types.get(extension, 'application/octet-stream')

        # Serve HTML inline so it can be embedded in iframes; other types are attachments
        as_attachment = False if extension == '.html' else True

        return send_from_directory(
            directory,
            base_name,
            mimetype=mime_type,
            as_attachment=as_attachment
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5005)
