import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import gensim
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
from scipy.stats import f_oneway
import matplotlib.pyplot as plt
import seaborn as sns

def get_topic_theme(words):
    """Detect the theme of a topic based on its top words."""
    # Define theme keywords
    themes = {
        'Politics': {'political', 'government', 'president', 'trump', 'election', 'democratic', 'republican', 'congress', 'senate'},
        'Technology': {'ai', 'tech', 'technology', 'digital', 'software', 'data', 'cyber', 'computer', 'internet'},
        'Military': {'military', 'war', 'defense', 'army', 'weapons', 'soldier', 'combat', 'troops', 'forces'},
        'Business': {'business', 'market', 'economy', 'financial', 'industry', 'company', 'corporate', 'trade'},
        'Social': {'social', 'community', 'people', 'public', 'society', 'cultural', 'education', 'health'},
        'International': {'international', 'global', 'world', 'foreign', 'countries', 'diplomacy', 'treaty'},
        'Security': {'security', 'threat', 'intelligence', 'surveillance', 'terrorism', 'cyber', 'defense'},
    }
    
    # Convert words to set for faster lookup
    word_set = set(words)
    
    # Count theme matches
    theme_scores = {}
    for theme, keywords in themes.items():
        matches = word_set.intersection(keywords)
        if matches:
            theme_scores[theme] = len(matches)
    
    # Return the theme with most matches, or 'General' if no strong theme
    if theme_scores:
        max_theme = max(theme_scores.items(), key=lambda x: x[1])
        if max_theme[1] >= 2:  # Require at least 2 matching words
            return max_theme[0]
    return 'General'

def perform_topic_modeling(df_final, n_topics=5, method='lda'):
    if df_final.empty or 'cleaned_text' not in df_final.columns:
        return df_final, {}, None
    texts = df_final['cleaned_text'].fillna('').tolist()

    # Advanced preprocessing
    import re
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')

    stop_words = set(stopwords.words('english'))
    # Add custom stop words
    custom_stops = {'said', 'says', 'would', 'could', 'also', 'like', 'new', 'one', 'two', 'first', 'last', 'year', 'today', 'says'}
    stop_words.update(custom_stops)

    processed_texts = []
    for text in texts:
        # Lowercase and remove special characters
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Tokenize
        words = word_tokenize(text)
        
        # Remove stopwords, numbers, and short words
        words = [word for word in words 
                if word not in stop_words 
                and len(word) > 2 
                and not word.isnumeric()]
        
        processed_texts.append(' '.join(words))

    # Use TF-IDF with better parameters
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        min_df=2,
        max_df=0.9,
        ngram_range=(1, 2)  # Include bigrams
    )
    tfidf_matrix = vectorizer.fit_transform(processed_texts)

    # Determine optimal number of topics based on data size
    n_docs = len(texts)
    n_topics = min(n_topics, max(2, n_docs // 3))  # Adjust topics based on document count
    
    if method == 'lda':
        model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20,
            learning_decay=0.7,
            learning_offset=50.,
            doc_topic_prior=None,
            topic_word_prior=None
        )
    elif method == 'nmf':
        model = NMF(
            n_components=n_topics,
            random_state=42,
            max_iter=400,
            alpha=.1,
            l1_ratio=.5,
            init='nndsvd'
        )

    # Fit the model and get topic-term matrix
    topic_matrix = model.fit_transform(tfidf_matrix)
    feature_names = vectorizer.get_feature_names_out()

    # Calculate topic coherence scores
    topic_coherence = []
    topics = {}
    
    for topic_idx, topic in enumerate(model.components_):
        # Get top words for this topic
        top_indices = topic.argsort()[:-11:-1]
        top_words = [feature_names[i] for i in top_indices]
        
        # Calculate topic coherence score
        word_scores = topic[top_indices]
        coherence = np.mean(word_scores)
        topic_coherence.append(coherence)
        
        # Store topic with coherence score
        topic_name = f'Topic {topic_idx + 1}'
        if coherence > 0.01:  # Filter out incoherent topics
            topics[topic_name] = {
                'words': top_words,
                'coherence': coherence,
                'theme': get_topic_theme(top_words)
            }
        else:
            # Keep a lightweight record so we can fallback if no topics pass the threshold
            topics.setdefault(topic_name, {
                'words': top_words,
                'coherence': coherence,
                'theme': get_topic_theme(top_words)
            })

    # Add topic assignments to df
    df_final['dominant_topic'] = topic_matrix.argmax(axis=1)

    return df_final, topics, model

def advanced_sentiment_analysis(df_final):
    if df_final is None or df_final.empty or 'cleaned_text' not in df_final.columns:
        return pd.DataFrame()
        
    analyzer = SentimentIntensityAnalyzer()

    sentiments = []
    for text in df_final['cleaned_text'].fillna(''):
        try:
            # VADER sentiment analysis
            vader_scores = analyzer.polarity_scores(text)
            
            # TextBlob sentiment analysis with error handling
            try:
                blob = TextBlob(str(text))
                textblob_polarity = blob.sentiment.polarity
                textblob_subjectivity = blob.sentiment.subjectivity
            except:
                textblob_polarity = 0.0
                textblob_subjectivity = 0.0
            
            # Create sentiment scores
            sentiment_scores = {
                'vader_neg': max(0.0, min(1.0, vader_scores['neg'])),
                'vader_neu': max(0.0, min(1.0, vader_scores['neu'])),
                'vader_pos': max(0.0, min(1.0, vader_scores['pos'])),
                'vader_compound': max(-1.0, min(1.0, vader_scores['compound'])),
                'textblob_polarity': max(-1.0, min(1.0, textblob_polarity)),
                'textblob_subjectivity': max(0.0, min(1.0, textblob_subjectivity)),
                'sentiment': max(-1.0, min(1.0, (vader_scores['compound'] + textblob_polarity) / 2))
            }
            
            sentiments.append(sentiment_scores)
        except Exception as e:
            print(f"Error in sentiment analysis: {str(e)}")
            sentiments.append({
                'vader_neg': 0.0,
                'vader_neu': 1.0,
                'vader_pos': 0.0,
                'vader_compound': 0.0,
                'textblob_polarity': 0.0,
                'textblob_subjectivity': 0.0,
                'sentiment': 0.0
            })

    sentiment_df = pd.DataFrame(sentiments)
    df_final = pd.concat([df_final.reset_index(drop=True), sentiment_df], axis=1)

    return df_final

def statistical_analysis(df_final):
    # Correlation matrix for numerical features
    num_cols = df_final.select_dtypes(include=[np.number]).columns
    corr_matrix = df_final[num_cols].corr()

    # ANOVA for clusters vs features
    cluster_groups = [df_final[df_final['cluster'] == c]['polarity'] for c in df_final['cluster'].unique()]
    if len(cluster_groups) > 1:
        f_stat, p_val = f_oneway(*cluster_groups)
        print(f"ANOVA for polarity across clusters: F={f_stat:.3f}, p={p_val:.3f}")

    return corr_matrix

def coherence_score(df_final, topics_dict, n_topics):
    texts = [text.split() for text in df_final['cleaned_text'].fillna('').tolist()]
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(text) for text in texts]

    lda_model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=n_topics, random_state=42)
    coherence_model = CoherenceModel(model=lda_model, texts=texts, dictionary=dictionary, coherence='c_v')
    coherence_score = coherence_model.get_coherence()

    return coherence_score

def generate_lda_vis(df_final, n_topics=5):
    texts = [text.split() for text in df_final['cleaned_text'].fillna('').tolist()]
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(text) for text in texts]

    lda_model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=n_topics, random_state=42)
    vis = gensimvis.prepare(lda_model, corpus, dictionary)
    pyLDAvis.save_html(vis, 'reports/lda_visualization.html')

    return vis
