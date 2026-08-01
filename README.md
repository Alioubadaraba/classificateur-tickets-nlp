# TP10 — Projet Final NLP — Sujet C : Classificateur de tickets de service client

Système de tri automatique de tickets/e-mails clients (5 catégories), avec baseline
TF-IDF + LinearSVC, modèle avancé DistilBERT fine-tuné, évaluation, et application
Streamlit interactive.

## Structure du projet

```
.
├── data/
│   └── tickets_dataset.csv          # dataset (1300 tickets, 5 catégories)
├── generate_dataset.py              # script de génération du dataset synthétique
├── TP10_Projet_Classificateur_Tickets.ipynb   # notebook complet (exploration → modèles → éval)
├── app.py                           # application Streamlit
├── requirements.txt
├── models/
│   └── baseline_pipeline.joblib     # généré par le notebook (section 3)
└── distilbert-tickets-final/        # généré par le notebook (section 4), non versionné (trop lourd)
```

## Catégories

| Catégorie | Description |
|---|---|
| Facturation & Paiement | prélèvements, factures, moyens de paiement |
| Livraison & Commande | suivi colis, retards, adresses |
| Retour & Remboursement | retours produit, remboursements |
| Support technique / Bug | erreurs applicatives, connexion, bugs |
| Question générale / Autre | horaires, informations, RGPD, autres |

⚠️ **Le dataset fourni est semi-synthétique** (généré par templates + variabilité
lexicale) pour disposer immédiatement de ≥200 exemples/catégorie. Voir la section 6
du notebook (« Analyse honnête des limites ») pour la discussion complète de ce biais
et les recommandations avant un usage en production (remplacer par un vrai historique
de tickets, ex. dataset Kaggle *Customer IT Support Ticket Dataset*).

## ▶️ Comment relancer le projet

### 1. Sur Google Colab (recommandé pour la partie DistilBERT, GPU nécessaire)

1. Ouvrez `TP10_Projet_Classificateur_Tickets.ipynb` dans Colab
   (`Fichier > Importer un notebook`).
2. Activez un GPU : `Exécution > Modifier le type d'exécution > GPU (T4)`.
3. Uploadez `data/tickets_dataset.csv` (et `generate_dataset.py` si vous voulez
   régénérer/modifier le dataset) dans l'espace de travail Colab (`Fichier > Importer`),
   ou montez votre Google Drive.
4. Exécutez les cellules dans l'ordre :
   - Section 1-2 : exploration + split
   - Section 3 : baseline TF-IDF + LinearSVC (rapide, quelques secondes) →
     sauvegarde `models/baseline_pipeline.joblib`
   - Section 4 : DistilBERT fine-tuné (10-20 min sur GPU T4 selon epochs) →
     sauvegarde `distilbert-tickets-final/`
   - Section 5-7 : comparaison, analyse d'erreurs, limites

5. Téléchargez `models/baseline_pipeline.joblib` et le dossier
   `distilbert-tickets-final/` sur votre machine (ou poussez-les sur le Hub
   HuggingFace, cf. cellule commentée dans le notebook :
   `trainer.push_to_hub(...)`) pour les utiliser dans l'application.

### 2. En local

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# régénérer le dataset si besoin
python3 generate_dataset.py

# lancer Jupyter pour exécuter le notebook
jupyter notebook TP10_Projet_Classificateur_Tickets.ipynb

# une fois les modèles entraînés/sauvegardés :
streamlit run app.py
```

## 🚀 Déploiement de l'application (HuggingFace Spaces)

1. Créez un compte sur [huggingface.co](https://huggingface.co) puis un nouveau
   **Space** (`New Space`), SDK = **Streamlit**.
2. Poussez dans le Space :
   - `app.py`
   - `requirements.txt`
   - `models/baseline_pipeline.joblib`
   - le dossier `distilbert-tickets-final/` (ou modifiez `app.py` pour charger le
     modèle DistilBERT directement depuis le Hub avec
     `AutoModelForSequenceClassification.from_pretrained("votre-pseudo/distilbert-tickets-fr")`
     si vous l'avez poussé avec `trainer.push_to_hub(...)`).
3. Le Space se construit et déploie automatiquement. Récupérez l'URL publique pour
   le livrable « Application déployée ».

*Alternative :* déploiement sur Streamlit Community Cloud
(streamlit.io/cloud) en connectant votre repo GitHub.

## 📊 Résultats (sur le dataset fourni — voir notebook section 5-6 pour le détail et les limites)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| TF-IDF + LinearSVC | ~1.00 | ~1.00 |
| DistilBERT fine-tuné | à mesurer sur Colab (GPU requis) | à mesurer |

⚠️ Ces scores très élevés reflètent la nature semi-synthétique et facilement
séparable du dataset — pas nécessairement la performance attendue en conditions
réelles. Voir la discussion complète dans le notebook.

## 🎤 Pour la soutenance

- Démo live : `streamlit run app.py`, tester avec des messages écrits à la main
  (hors dataset d'entraînement) pour illustrer la robustesse (ou les limites) réelle
  du modèle.
- Présenter la comparaison baseline vs DistilBERT (section 5 du notebook).
- Assumer et présenter honnêtement les limites (section 6) : c'est un critère du
  barème (« analyse honnête des limites »).

## 👥 Auteurs

Aliou badara ba
