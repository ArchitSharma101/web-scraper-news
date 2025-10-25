from typing import Dict, List, Any, Tuple, Optional
from config import (
    MIN_ARTICLES, MAX_ARTICLES, SUPPORTED_LANGUAGES, DATE_RANGES,
    MIN_TOPICS, MAX_TOPICS, MIN_CLUSTERS, MAX_CLUSTERS,
    SENTIMENT_MODELS, READABILITY_METRICS, VIZ_TYPES, WORDCLOUD_TYPES,
    EXPORT_FORMATS, ERRORS
)

def validate_article_settings(params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate article-related settings."""
    errors = []
    
    # Validate keywords
    keywords = params.get('keywords', [])
    if not isinstance(keywords, list):
        errors.append('Keywords must be provided as a list')
    elif not keywords:
        errors.append('At least one keyword is required')
    elif any(not isinstance(k, str) or not k.strip() for k in keywords):
        errors.append('All keywords must be non-empty strings')
    
    # Validate max_articles
    max_articles = params.get('max_articles', MAX_ARTICLES)
    if not MIN_ARTICLES <= max_articles <= MAX_ARTICLES:
        errors.append(f'Max articles must be between {MIN_ARTICLES} and {MAX_ARTICLES}')

    # Validate results_per_keyword (how many results to fetch per keyword)
    results_per_keyword = params.get('results_per_keyword', 10)
    if not isinstance(results_per_keyword, int) or results_per_keyword < 1 or results_per_keyword > MAX_ARTICLES:
        errors.append(f'Results per keyword must be an integer between 1 and {MAX_ARTICLES}')

    # Validate language
    language = params.get('language', 'en')
    if language not in SUPPORTED_LANGUAGES:
        errors.append(f'Language {language} not supported. Available: {", ".join(SUPPORTED_LANGUAGES.keys())}')

    # Validate date range
    date_range = params.get('date_range', 7)
    if date_range not in DATE_RANGES:
        errors.append(f'Invalid date range. Available: {", ".join(map(str, DATE_RANGES.keys()))}')

    return len(errors) == 0, errors

def validate_analysis_settings(params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate analysis-related settings."""
    errors = []
    max_articles = params.get('max_articles', MAX_ARTICLES)

    # Validate topics
    n_topics = params.get('n_topics', MIN_TOPICS)
    if not MIN_TOPICS <= n_topics <= MAX_TOPICS:
        errors.append(f'Number of topics must be between {MIN_TOPICS} and {MAX_TOPICS}')
    if max_articles < MIN_ARTICLES and n_topics > MIN_TOPICS:
        errors.append(ERRORS['min_articles'])

    # Validate clusters
    n_clusters = params.get('n_clusters', MIN_CLUSTERS)
    if not MIN_CLUSTERS <= n_clusters <= MAX_CLUSTERS:
        errors.append(f'Number of clusters must be between {MIN_CLUSTERS} and {MAX_CLUSTERS}')
    if n_clusters > max_articles:
        errors.append(ERRORS['invalid_clusters'])
    if max_articles < MIN_ARTICLES and n_clusters > MIN_CLUSTERS:
        errors.append(ERRORS['min_articles'])

    # Validate sentiment model
    sentiment_model = params.get('sentiment_model', 'vader')
    if sentiment_model not in SENTIMENT_MODELS:
        errors.append(f'Invalid sentiment model. Available: {", ".join(SENTIMENT_MODELS.keys())}')

    # Validate readability metric
    readability = params.get('readability_metric', 'flesch')
    if readability not in READABILITY_METRICS:
        errors.append(f'Invalid readability metric. Available: {", ".join(READABILITY_METRICS.keys())}')

    return len(errors) == 0, errors

def validate_visualization_settings(params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate visualization-related settings."""
    errors = []

    # Validate visualization type
    viz_type = params.get('viz_type', 'pca')
    if viz_type not in VIZ_TYPES:
        errors.append(f'Invalid visualization type. Available: {", ".join(VIZ_TYPES.keys())}')

    # Validate word cloud type
    wordcloud = params.get('wordcloud_type', 'none')
    if wordcloud not in WORDCLOUD_TYPES:
        errors.append(f'Invalid word cloud type. Available: {", ".join(WORDCLOUD_TYPES.keys())}')

    return len(errors) == 0, errors

def validate_export_settings(params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate export-related settings."""
    errors = []

    # Validate export format
    export_format = params.get('export_format', 'html')
    if export_format not in EXPORT_FORMATS:
        errors.append(f'Invalid export format. Available: {", ".join(EXPORT_FORMATS.keys())}')

    return len(errors) == 0, errors

def validate_pipeline_params(params: Dict[str, Any]) -> Tuple[bool, Dict[str, List[str]]]:
    """Validate all pipeline parameters."""
    validation_results = {
        'article_settings': validate_article_settings(params),
        'analysis_settings': validate_analysis_settings(params),
        'visualization_settings': validate_visualization_settings(params),
        'export_settings': validate_export_settings(params)
    }
    
    all_valid = all(result[0] for result in validation_results.values())
    errors = {category: result[1] for category, result in validation_results.items() if result[1]}
    
    return all_valid, errors

def normalize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize and set default values for parameters."""
    normalized = {
        # Article settings
        'keywords': [k.strip() for k in params.get('keywords', ['AI']) if k.strip()],  # Filter out empty strings
        'results_per_keyword': min(max(int(params.get('results_per_keyword', 10)), 1), MAX_ARTICLES),
        'max_articles': min(max(params.get('max_articles', MAX_ARTICLES), MIN_ARTICLES), MAX_ARTICLES),
        'language': params.get('language', 'en'),
        'date_range': params.get('date_range', 7),
        'only_credible': params.get('only_credible', True),
        'include_images': params.get('include_images', False),
        
        # Analysis settings
        'n_topics': min(max(params.get('n_topics', MIN_TOPICS), MIN_TOPICS), MAX_TOPICS),
        'n_clusters': min(max(params.get('n_clusters', MIN_CLUSTERS), MIN_CLUSTERS), MAX_CLUSTERS),
        'sentiment_model': params.get('sentiment_model', 'vader'),
        'readability_metric': params.get('readability_metric', 'flesch'),
        
        # Visualization settings
        'viz_type': params.get('viz_type', 'pca'),
        'wordcloud_type': params.get('wordcloud_type', 'none'),
        
        # Export settings
        'export_format': params.get('export_format', 'html')
    }
    
    return normalized