import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer
import joblib

def perform_clustering(df_final, n_clusters=2):
    # 1. Scale features
    X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore')
    # Drop columns that are all NaN
    X = X.dropna(axis=1, how='all')
    # Impute missing values with mean
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # 2. Reduce dimensionality for clustering (optional but helps with 2000+ features)
    n_components = min(50, min(X_scaled.shape))  # ensure n_components <= min(n_samples, n_features)
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    # 3. Apply KMeans clustering
    kmeans = KMeans(n_clusters=min(n_clusters, len(X_pca)), random_state=42)
    clusters = kmeans.fit_predict(X_pca)

    # 4. Add cluster labels to df
    df_final['cluster'] = clusters

    # 5. Evaluate clustering if more than 1 cluster and at least 3 samples (silhouette requires at least 2 clusters and 2 samples per cluster effectively)
    if len(set(clusters)) > 1 and len(clusters) >= 3:
        silhouette = silhouette_score(X_pca, clusters)
        db_score = davies_bouldin_score(X_pca, clusters)
        print(f"Silhouette Score: {silhouette:.3f}")
        print(f"Davies-Bouldin Score: {db_score:.3f}")
    else:
        silhouette = 0.0
        db_score = 0.0
        print("Only one cluster found or insufficient samples for evaluation, evaluation skipped.")

    return df_final, silhouette, db_score

def prepare_ml_data(df_final):
    # Features: all columns except label, url, text
    X = df_final.drop(columns=['label', 'url', 'cleaned_text'], errors='ignore')

    # Labels: column that tells if article is fake/biased (assuming added later)
    y = df_final['label'] if 'label' in df_final.columns else None

    # Split into train and test sets
    if y is not None:
        # Drop columns that are all NaN
        X = X.dropna(axis=1, how='all')
        # Impute missing values with mean
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
    else:
        return None

def detect_anomalies(df_final):
    # Use Isolation Forest for anomaly detection
    X = df_final.drop(columns=['url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
    # Drop columns that are all NaN
    X = X.dropna(axis=1, how='all')
    # Impute missing values with mean
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    anomalies = iso_forest.fit_predict(X_imputed)
    df_final['anomaly'] = anomalies  # -1 for anomalies, 1 for normal
    return df_final

def train_supervised_model(df_final, target_col='label'):
    if target_col not in df_final.columns:
        print("No target labels found for supervised learning.")
        return None

    X = df_final.drop(columns=[target_col, 'url', 'cleaned_text', 'tld'], errors='ignore').select_dtypes(include=[np.number])
    y = df_final[target_col]

    # Drop columns that are all NaN
    X = X.dropna(axis=1, how='all')
    # Impute missing values with mean
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.3f}")

    # Test predictions
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, 'models/logistic_model.pkl')

    return model, cv_scores.mean()
