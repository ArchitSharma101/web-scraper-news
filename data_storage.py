import pandas as pd
import sqlite3
import os
import pickle
import json

def save_dataframe(df, filename, format='csv', output_dir='data'):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{filename}.{format}")

    if format == 'csv':
        df.to_csv(filepath, index=False)
    elif format == 'json':
        df.to_json(filepath, orient='records')
    elif format == 'pickle':
        with open(filepath, 'wb') as f:
            pickle.dump(df, f)
    elif format == 'excel':
        df.to_excel(filepath, index=False)

    print(f"DataFrame saved to {filepath}")

def load_dataframe(filename, format='csv', input_dir='data'):
    filepath = os.path.join(input_dir, f"{filename}.{format}")

    if format == 'csv':
        return pd.read_csv(filepath)
    elif format == 'json':
        return pd.read_json(filepath)
    elif format == 'pickle':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    elif format == 'excel':
        return pd.read_excel(filepath)

def save_to_sqlite(df, table_name, db_path='data/news_analytics.db'):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists='replace', index=False)
    conn.close()
    print(f"Data saved to SQLite table '{table_name}' in {db_path}")

def load_from_sqlite(table_name, db_path='data/news_analytics.db'):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df

def save_model(model, filename, output_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{filename}.pkl")
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")

def load_model(filename, input_dir='models'):
    filepath = os.path.join(input_dir, f"{filename}.pkl")
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def save_config(config_dict, filename='config.json', output_dir='config'):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=4)
    print(f"Config saved to {filepath}")

def load_config(filename='config.json', input_dir='config'):
    filepath = os.path.join(input_dir, filename)
    with open(filepath, 'r') as f:
        return json.load(f)
