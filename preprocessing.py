import re
import nltk
import spacy
import pandas as pd
import numpy as np
from textblob import TextBlob
from collections import Counter
from urllib.parse import urlparse
from nltk.corpus import stopwords
from textstat import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
import gensim.downloader as api

# Downloads (assuming run once)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    pass
stop_words = set(stopwords.words('english'))
nlp = spacy.load('en_core_web_sm')

# Load pre-trained embeddings
try:
    word_vectors = api.load("glove-wiki-gigaword-100")  # 100d embeddings
except:
    word_vectors = None

def advanced_preprocess(url, text):
    try:
        if not text or not isinstance(text, str):
            return None
        text = re.sub(r'\s+', ' ', text)
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        words = nltk.word_tokenize(text)
        words = [w for w in words if w not in stop_words]
        cleaned_text = " ".join(words)
        doc = nlp(cleaned_text)

        # Lexical features
        num_words = len(doc)
        num_unique_words = len(set([token.text for token in doc]))
        avg_word_len = np.mean([len(token.text) for token in doc]) if doc else 0
        type_token_ratio = num_unique_words / num_words if num_words > 0 else 0
        hapax_legomena = len([token.text for token in doc if cleaned_text.count(token.text) == 1])

        # POS & NER
        pos_counts = Counter([token.pos_ for token in doc])
        ner_counts = Counter([ent.label_ for ent in doc.ents])

        # Readability
        flesch = textstat.flesch_reading_ease(text)
        fk_grade = textstat.flesch_kincaid_grade(text)
        smog = textstat.smog_index(text)
        avg_sentence_len = np.mean([len(sent.text.split()) for sent in doc.sents]) if doc.sents else 0

        # Sentiment
        blob = TextBlob(cleaned_text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Character stats
        num_digits = sum(c.isdigit() for c in text)
        num_upper = sum(c.isupper() for c in text)
        num_punct = sum(c in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~' for c in text)
        char_len = len(text)

        # URL features
        parsed = urlparse(url)
        tld = parsed.netloc.split('.')[-1] if '.' in parsed.netloc else ''
        path_depth = len(parsed.path.split('/'))
        query_params = len(parsed.query.split('&')) if parsed.query else 0
        subdomain_len = len(parsed.netloc.split('.')[0])

        # Extract date if available (simple regex for YYYY-MM-DD)
        date_match = re.search(r'\b\d{4}-\d{2}-\d{2}\b', url)
        article_date = date_match.group(0) if date_match else None

        # Word embeddings stats
        if word_vectors:
            vecs = np.array([word_vectors[w] for w in words if w in word_vectors])
            if len(vecs) > 0:
                emb_mean = vecs.mean(axis=0)
                emb_std = vecs.std(axis=0)
                emb_min = vecs.min(axis=0)
                emb_max = vecs.max(axis=0)
            else:
                emb_mean = np.zeros(100)
                emb_std = np.zeros(100)
                emb_min = np.zeros(100)
                emb_max = np.zeros(100)
        else:
            emb_mean = np.zeros(100)
            emb_std = np.zeros(100)
            emb_min = np.zeros(100)
            emb_max = np.zeros(100)

        # Compile features
        features = {
            'url': url,
            'cleaned_text': cleaned_text,
            'num_words': num_words,
            'num_unique_words': num_unique_words,
            'avg_word_len': avg_word_len,
            'type_token_ratio': type_token_ratio,
            'hapax_legomena': hapax_legomena,
            'flesch': flesch,
            'fk_grade': fk_grade,
            'smog': smog,
            'avg_sentence_len': avg_sentence_len,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'num_digits': num_digits,
            'num_upper': num_upper,
            'num_punct': num_punct,
            'char_len': char_len,
            'tld': tld,
            'path_depth': path_depth,
            'query_params': query_params,
            'subdomain_len': subdomain_len,
            'date': article_date
        }

        # Add POS & NER counts
        for pos_tag in ['NOUN','VERB','ADJ','ADV','PRON','PROPN','NUM','DET','ADP','CONJ','SCONJ','PUNCT','SYM','X']:
            features[f'pos_{pos_tag}'] = pos_counts.get(pos_tag, 0)
        for ner_tag in ['PERSON','ORG','GPE','LOC','DATE','TIME','MONEY','PRODUCT','EVENT','WORK_OF_ART']:
            features[f'ner_{ner_tag}'] = ner_counts.get(ner_tag, 0)

        # Add embedding stats
        for i in range(100):
            features[f'emb_mean_{i}'] = emb_mean[i]
            features[f'emb_std_{i}'] = emb_std[i]
            features[f'emb_min_{i}'] = emb_min[i]
            features[f'emb_max_{i}'] = emb_max[i]

        return features

    except Exception as e:
        print(f"Error preprocessing {url}: {e}")
        return None

def extract_features(df):
    print(f"Starting feature extraction for {len(df)} articles")
    data = []
    cleaned_texts = []
    for idx, row in df.iterrows():
        feat = advanced_preprocess(row['url'], row['text'])
        if feat:
            data.append(feat)
            cleaned_texts.append(feat['cleaned_text'])
        else:
            print(f"Preprocessing failed for article {idx}")
    df_adv = pd.DataFrame(data)
    print(f"Advanced features extracted for {len(df_adv)} articles")

    if not cleaned_texts:
        print("No successful preprocessing, returning empty DataFrame")
        return pd.DataFrame()  # Return empty if no successful preprocessing

    # Extract TF-IDF features (top 500 words to reduce lag)
    tfidf = TfidfVectorizer(max_features=500)
    tfidf_matrix = tfidf.fit_transform(cleaned_texts)
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=[f'tfidf_{w}' for w in tfidf.get_feature_names_out()])
    print(f"TF-IDF features: {tfidf_df.shape[1]}")

    # POS n-grams (bigrams & trigrams, top 200 to reduce lag)
    pos_texts = []
    for text in cleaned_texts:
        doc = nlp(text)
        pos_tags = [token.pos_ for token in doc]
        pos_texts.append(" ".join(pos_tags))
    vectorizer = CountVectorizer(ngram_range=(2,3), max_features=200)
    pos_matrix = vectorizer.fit_transform(pos_texts)
    posng_df = pd.DataFrame(pos_matrix.toarray(), columns=[f'posng_{w}' for w in vectorizer.get_feature_names_out()])
    print(f"POS n-gram features: {posng_df.shape[1]}")

    # Concatenate TF-IDF and POS n-grams
    df_final = pd.concat([df_adv.reset_index(drop=True), tfidf_df, posng_df], axis=1)
    print(f"Total features: {df_final.shape[1]} for {len(df_final)} articles")
    return df_final
