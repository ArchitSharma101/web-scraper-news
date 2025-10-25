import pandas as pd
import logging
try:
    from newspaper import Article
except ImportError:
    Article = None
from data_collection import get_news_urls
from preprocessing import extract_features
from modeling import perform_clustering, prepare_ml_data, detect_anomalies, train_supervised_model
from analytics import perform_topic_modeling, advanced_sentiment_analysis, statistical_analysis, coherence_score, generate_lda_vis
from visualization import create_static_plots, create_wordcloud, create_interactive_dashboard, create_3d_visualization, create_tsne_visualization
from reporting import save_to_database, export_data, generate_html_report, generate_pdf_report
from data_storage import save_dataframe
from config import N_TOPICS, N_CLUSTERS, VIZ_TYPE, REPORT_PATH, DB_PATH, EXPORT_FORMATS, MAX_ARTICLES

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_articles(urls):
    articles = []
    for url in urls:
        try:
            if Article:
                article = Article(url)
                article.download()
                article.parse()
                text = article.text
                print(f"Fetched article from {url}: text length {len(text)}")
                if text.strip():
                    articles.append({'url': url, 'text': text})
                else:
                    print(f"Empty text for {url}, skipping")
            else:
                articles.append({'url': url, 'text': 'Mock text for testing'})
        except Exception as e:
            print(f"Error fetching {url}: {e}")
    return pd.DataFrame(articles)

def run_pipeline(keywords, results_per_keyword=50, only_credible=True, n_clusters=N_CLUSTERS):
    logging.info("Starting news analytics pipeline")

    # Step 1: Collect URLs
    urls = get_news_urls(keywords, results_per_keyword, only_credible)
    logging.info(f"Collected {len(urls)} URLs")

    # Step 2: Fetch articles (limit to MAX_ARTICLES)
    urls = urls[:MAX_ARTICLES]
    df = fetch_articles(urls)
    logging.info(f"Fetched {len(df)} articles")
    if df.empty:
        logging.warning("No articles fetched, skipping remaining steps")
        return pd.DataFrame(), None

    # Step 3: Extract features
    df_final = extract_features(df)
    if df_final.empty:
        logging.warning("No features extracted, skipping remaining steps")
        return pd.DataFrame(), None
    logging.info(f"Extracted features: {df_final.shape[1]} features per article")

    # Step 4: Perform clustering
    df_clustered, silhouette, db_score = perform_clustering(df_final, n_clusters)
    logging.info("Clustering completed")

    # Step 5: Detect anomalies
    df_clustered = detect_anomalies(df_clustered)
    logging.info("Anomaly detection completed")

    # Step 6: Advanced analytics
    df_analytics = advanced_sentiment_analysis(df_clustered)
    df_analytics, topics, topic_model = perform_topic_modeling(df_analytics, N_TOPICS)
    corr_matrix = statistical_analysis(df_analytics)
    coherence = coherence_score(df_analytics, topics, N_TOPICS)
    logging.info("Advanced analytics completed")

    # Step 7: Prepare ML data
    ml_data = prepare_ml_data(df_analytics)
    if ml_data:
        logging.info("ML data prepared")
        # Try supervised learning if labels exist
        model, cv_score = train_supervised_model(df_analytics)
    else:
        logging.info("No labels found for supervised ML")

    # Step 8: Generate visualizations
    if VIZ_TYPE == "static":
        create_static_plots(df_analytics)
        for cluster in df_analytics['cluster'].unique():
            create_wordcloud(df_analytics, cluster)
    else:
        create_interactive_dashboard(df_analytics)
        create_3d_visualization(df_analytics)
        create_tsne_visualization(df_analytics)
    generate_lda_vis(df_analytics, N_TOPICS)
    logging.info("Visualizations generated")

    # Step 9: Generate reports
    save_to_database(df_analytics, DB_PATH)
    export_data(df_analytics, EXPORT_FORMATS)
    generate_html_report(df_analytics, topics, silhouette, db_score, REPORT_PATH)
    generate_pdf_report(df_analytics, topics, silhouette, db_score)
    save_dataframe(df_analytics, 'final_results')
    logging.info("Reports generated")

    logging.info("Pipeline completed successfully")
    return df_analytics, ml_data

if __name__ == "__main__":
    keywords = ["AI in healthcare", "climate change", "cybersecurity"]
    df_result, ml_result = run_pipeline(keywords)
    print("Pipeline completed")
