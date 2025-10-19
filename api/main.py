from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import torch
import spacy
import shap
import uvicorn

# ==============================
# Configuration
# ==============================
MODEL_PATH = "fine_tuned_model"  # dossier du modèle fine-tuné
BASE_MODEL = "distilbert-base-uncased"

# Charger Spacy pour l’analyse d’entités
nlp = spacy.load("en_core_web_sm")

# Charger le modèle fine-tuné
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Création de l’app FastAPI
app = FastAPI(title="Détecteur de Biais Politique API")

# ==============================
# Données entrantes
# ==============================
class TextInput(BaseModel):
    text: str

# ==============================
# Fonction d’explication SHAP
# ==============================
def explain_prediction(text, model, tokenizer):
    """Retourne les mots influents pour la prédiction."""
    try:
        explainer = shap.Explainer(lambda x: model(**tokenizer(x, return_tensors="pt", padding=True, truncation=True, max_length=128)).logits,
                                   tokenizer)
        shap_values = explainer([text])
        words = shap_values.data[0]
        scores = shap_values.values[0]
        return {"top_words": words[:10], "scores": scores[:10].tolist()}
    except Exception as e:
        return {"top_words": [], "scores": [], "error": str(e)}

# ==============================
# Route principale
# ==============================
@app.post("/predict")
async def predict_bias(input: TextInput):
    text = input.text

    # Tokenisation correcte
    inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)

    # Vérification de la forme
    if inputs["input_ids"].dim() != 2:
        raise ValueError(f"input_ids has unexpected shape: {inputs['input_ids'].shape}. Expected 2D tensor.")

    # Prédiction du biais
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        predicted_label = torch.argmax(probs, dim=-1).item()

    label_map = {0: "Gauche", 1: "Centre", 2: "Droite"}
    bias = label_map.get(predicted_label, "Inconnu")

    # Analyse de sentiment
    sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    sentiment = sentiment_analyzer(text)[0]

    # Extraction d'entités politiques
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents if ent.label_ in ["PERSON", "ORG", "GPE"]]

    # Explication SHAP
    explanation = explain_prediction(text, model, tokenizer)

    # Reformulation neutre simple
    reformulation = text.replace("radical", "balanced").replace("extreme", "moderate")

    return {
        "bias": bias,
        "probabilities": probs.tolist()[0],
        "sentiment": sentiment,
        "entities": entities,
        "explanation": explanation,
        "neutral_reformulation": reformulation
    }

# ==============================
# Lancement du serveur
# ==============================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
