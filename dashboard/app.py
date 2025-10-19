import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Détecteur de Biais Politique", layout="centered")
st.title("Détecteur de Biais Politique")

st.markdown("Analysez la polarité politique, le ton et les entités dans un texte de presse.")

# Entrée utilisateur
user_input = st.text_area("Entrez un texte ou collez un article :", "")
uploaded_file = st.file_uploader("Ou téléversez un fichier texte :", type="txt")

if st.button("Analyser"):
    if user_input or uploaded_file:
        text = user_input if user_input else uploaded_file.read().decode("utf-8")

        with st.spinner("Analyse en cours..."):
            response = requests.post(API_URL, json={"text": text})
            result = response.json()

        # Résultats
        st.subheader("Résultats de l’analyse")
        st.write(f"**Biais politique prédit :** {result['bias']}")
        st.write(f"**Probabilités :** {result['probabilities']}")
        st.write(f"**Sentiment :** {result['sentiment']}")
        st.write(f"**Entités politiques détectées :** {result['entities']}")

        if "explanation" in result:
            exp = result["explanation"]
            if exp.get("top_words"):
                st.write("**Mots les plus influents :**")
                for w, s in zip(exp["top_words"], exp["scores"]):
                    st.write(f"- `{w}` (score {round(s, 3)})")

        st.subheader("🕊 Reformulation neutre")
        st.write(result["neutral_reformulation"])

        # Visualisation simple (placeholder)
        data = pd.DataFrame({
            "Date": ["2023-01", "2023-02", "2023-03"],
            "Biais": ["Gauche", "Centre", "Droite"]
        })
        fig = px.line(data, x="Date", y="Biais", title="Évolution simulée du biais médiatique")
        st.plotly_chart(fig)

    else:
        st.warning("Veuillez saisir un texte ou téléverser un fichier.")
