```markdown
# Détecteur de Biais Politique

Ce projet utilise un modèle de langage fine-tuné pour détecter le biais politique dans les articles de presse, avec une API FastAPI, une interface Streamlit, et un suivi longitudinal.

## Prérequis
- Python 3.8+
- GPU recommandé pour le fine-tuning
- Clé NewsAPI pour le suivi longitudinal

## Installation
1. Cloner le dépôt :
   ```bash
   git clone https://github.com/kenkleven/biais_politique
   cd biais_politique
   ```
2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
3. Télécharger le modèle spaCy :
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Utilisation
1. **Préparer les données** :
   - Placez le fichier `allsides_data.csv` dans le dossier `data/`.
   - Exécutez :
     ```bash
     python data/prepare_data.py
     ```
2. **Fine-tuner le modèle** :
   ```bash
   python models/fine_tune_model.py
   ```
3. **Lancer l’API** :
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
4. **Lancer l’interface Streamlit** :
   ```bash
   streamlit run dashboard/app.py
   ```
5. **Exécuter l’analyse longitudinale** :
   - Configurez votre clé NewsAPI dans `analysis/longitudinal_analysis.py`.
   - Exécutez :
     ```bash
     python analysis/longitudinal_analysis.py
     ```

## Structure du Projet
- `data/prepare_data.py` : Préparation et nettoyage des données.
- `models/fine_tune_model.py` : Fine-tuning du modèle DistilBERT avec LoRA.
- `api/main.py` : API FastAPI pour les prédictions.
- `dashboard/app.py` : Interface Streamlit pour la visualisation.
- `analysis/longitudinal_analysis.py` : Analyse quotidienne des biais.

## Données
- Utilisez le jeu de données AllSides (non inclus, à télécharger séparément).
- Format attendu : CSV avec colonnes `text` (contenu de l’article) et `bias` (gauche, centre, droite).

## Déploiement
- Héberger l’API sur une plateforme comme Heroku ou AWS.
- Utiliser une base de données comme SQLite pour stocker les résultats longitudinaux.

## Limitations
- Nécessite une clé NewsAPI valide pour le suivi longitudinal.
- Le modèle peut nécessiter un GPU pour un fine-tuning rapide.
- La reformulation neutre est basique et peut être améliorée avec un modèle de génération comme T5.

## Contact
Pour toute question, contactez kenkleven50@gmail.com.
```

---

### **Instructions pour Exécuter le Projet**
1. **Configurer l’environnement** :
   - Créez un dossier `political_bias_detector` et placez les fichiers ci-dessus dans la structure indiquée.
   - Installez les dépendances avec `pip install -r requirements.txt`.
   - Téléchargez le modèle spaCy : `python -m spacy download en_core_web_sm`.

2. **Obtenir les données** :
   - Téléchargez le jeu de données AllSides (non inclus ici) et placez-le dans `data/allsides_data.csv`.
   - Assurez-vous que le CSV a les colonnes `text` (contenu de l’article) et `bias` (gauche, centre, droite).

3. **Exécuter les étapes** :
   - Préparez les données : `python data/prepare_data.py`.
   - Fine-tunez le modèle : `python models/fine_tune_model.py`.
   - Lancez l’API : `uvicorn api.main:app --host 0.0.0.0 --port 8000`.
   - Lancez Streamlit : `streamlit run dashboard/app.py`.
   - Exécutez l’analyse longitudinale : configurez une clé NewsAPI et exécutez `python analysis/longitudinal_analysis.py`.

4. **Accéder au tableau de bord** :
   - Ouvrez `http://localhost:8501` dans votre navigateur pour voir l’interface Streamlit.

5. **Suivi longitudinal** :
   - Obtenez une clé NewsAPI à partir de `https://newsapi.org`.
   - Mettez à jour `NEWS_API_KEY` dans `analysis/longitudinal_analysis.py`.

---

### **Notes Importantes**
- **Données AllSides** : Vous devez télécharger le jeu de données AllSides séparément, car il n’est pas inclus ici. Une alternative est d’utiliser un jeu de données similaire avec des articles étiquetés (par ex., via Kaggle).
- **Clé NewsAPI** : Inscrivez-vous sur `https://newsapi.org` pour obtenir une clé gratuite pour le suivi longitudinal.
- **Performance** : Le fine-tuning nécessite un GPU pour être efficace. Utilisez Google Colab ou une machine avec NVIDIA si possible.
- **Reformulation neutre** : La reformulation actuelle est basique (remplacement de mots). Pour une version plus avancée, envisagez d’utiliser un modèle comme T5 fine-tuné.
- **Explicabilité** : SHAP est utilisé pour les explications, mais LIME peut être une alternative si les performances sont lentes.