import requests
from newsapi import NewsApiClient
import pandas as pd
import sqlite3
from datetime import datetime
import os

# Configuration
API_URL = "http://localhost:8000/predict"
NEWS_API_KEY = "votre_clé_newsapi"  # Remplacer par une clé valide
DB_PATH = "bias_database.db"

def collect_articles(sources="cnn,bbc-news,fox-news"):
    """Collecter les articles du jour avec NewsAPI."""
    newsapi = NewsApiClient(api_key=NEWS_API_KEY)
    articles = newsapi.get_everything(sources=sources, from_param=datetime.now().strftime("%Y-%m-%d"))
    return articles['articles']

def analyze_articles(articles):
    """Analyser les articles pour détecter le biais."""
    results = []
    for article in articles:
        response = requests.post(API_URL, json={"text": article['content']})
        result = response.json()
        results.append({
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": article['source']['name'],
            "bias": result['bias'],
            "probabilities": result['probabilities']
        })
    return results

def save_to_db(results):
    """Sauvegarder les résultats dans SQLite."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.DataFrame(results)
    df.to_sql("bias_results", conn, if_exists="append", index=False)
    conn.close()

def longitudinal_analysis():
    """Analyser l'évolution du biais."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM bias_results", conn)
    conn.close()
    
    # Générer un graphique
    df_grouped = df.groupby(['date', 'source', 'bias']).mean().reset_index()
    print(df_grouped)  # Remplacer par une visualisation réelle dans Streamlit

if __name__ == "__main__":
    articles = collect_articles()
    results = analyze_articles(articles)
    save_to_db(results)
    longitudinal_analysis()