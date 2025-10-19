import pandas as pd
import spacy
from transformers import AutoTokenizer
import re
import os

# Charger le modèle spaCy pour l'extraction d'entités
nlp = spacy.load("en_core_web_sm")

# Configuration
DATA_PATH = "data/allsides_balanced_news_headlines-texts.csv"
OUTPUT_DIR = "processed_data"
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 512

def clean_text(text):
    """Nettoyer le texte : suppression des balises HTML, caractères spéciaux, etc."""
    # Vérifier si le texte est une chaîne valide
    if not isinstance(text, str):
        return ""  # Retourner une chaîne vide pour les valeurs non textuelles
    text = re.sub(r'<[^>]+>', '', text)  # Supprimer HTML
    text = re.sub(r'[^\w\s]', '', text)  # Supprimer ponctuation
    return text.lower().strip()

def extract_entities(text):
    """Extraire les entités politiques avec spaCy."""
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents if ent.label_ in ["PERSON", "ORG", "GPE"]]
    return entities

def prepare_data(input_file, output_dir):
    """Préparer les données pour le fine-tuning."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Charger les données
    df = pd.read_csv(input_file)
    
    # Nettoyer les textes et extraire les entités
    df['cleaned_text'] = df['text'].apply(clean_text)
    df['entities'] = df['cleaned_text'].apply(extract_entities)
    
    # Encoder les étiquettes de biais
    label_map = {'left': 0, 'center': 1, 'right': 2}
    df['label'] = df['bias_rating'].map(label_map)
    
    # Tokenisation
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize_function(text):
        return tokenizer(text, padding='max_length', truncation=True, max_length=MAX_LENGTH)
    
    tokenized = df['cleaned_text'].apply(tokenize_function)
    
    # Sauvegarder les données tokenisées
    df[['input_ids', 'attention_mask']] = pd.DataFrame(tokenized.tolist())
    df[['input_ids', 'attention_mask', 'label']].to_pickle(os.path.join(output_dir, 'processed_data.pkl'))
    
    print(f"Données préparées et sauvegardées dans {output_dir}")

if __name__ == "__main__":
    prepare_data(DATA_PATH, OUTPUT_DIR)