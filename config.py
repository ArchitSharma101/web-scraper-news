# Configuration file for constants
import os

# Load API key from environment for production; keep empty string as default for local dev
API_KEY = os.getenv('API_KEY', '')
CREDIBLE_DOMAINS = ["bbc.com", "reuters.com", "thehindu.com", "cnn.com", "nytimes.com", "theguardian.com", 
                   "washingtonpost.com", "apnews.com", "bloomberg.com", "ft.com"]

# Article Settings
MIN_ARTICLES = 5  # Minimum articles needed for analysis
MAX_ARTICLES = 200  # Maximum limit for processing
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German'
}
DATE_RANGES = {
    1: '24h',
    7: '7d',
    30: '30d',
    90: '90d'
}

# Analysis Settings
MIN_TOPICS = 2
MAX_TOPICS = 10
MIN_CLUSTERS = 2
MAX_CLUSTERS = 5
SENTIMENT_MODELS = {
    'vader': 'VADER Sentiment',
    'textblob': 'TextBlob',
    'both': 'Both'
}
READABILITY_METRICS = {
    'flesch': 'Flesch Reading Ease',
    'dale_chall': 'Dale-Chall',
    'both': 'Both'
}

# Visualization Settings
VIZ_TYPES = {
    'pca': 'PCA',
    'tsne': 't-SNE',
    'both': 'Both'
}
WORDCLOUD_TYPES = {
    'none': 'None',
    'overall': 'Overall',
    'per_cluster': 'Per Cluster'
}

# Export Settings
EXPORT_FORMATS = {
    'html': {'ext': '.html', 'mime': 'text/html'},
    'pdf': {'ext': '.pdf', 'mime': 'application/pdf'},
    'csv': {'ext': '.csv', 'mime': 'text/csv'},
    'json': {'ext': '.json', 'mime': 'application/json'}
}

# Paths
REPORT_PATH = "reports/news_analytics_report.html"
DB_PATH = "data/news_analytics.db"
EXPORTS_DIR = "exports"
IMAGES_DIR = "data/images"

# Error Messages
ERRORS = {
    'min_articles': f'Minimum {MIN_ARTICLES} articles required for analysis',
    'invalid_clusters': 'Number of clusters cannot exceed number of articles',
    'language_unsupported': 'Selected language is not supported',
    'date_range_invalid': 'Invalid date range selected',
    'no_articles': 'No articles found for the given criteria'
}
