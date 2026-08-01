"""
Application Streamlit — Classificateur de tickets de service client
Sujet C — TP10 Projet Final NLP

Lancement local : streamlit run app.py
Déploiement    : voir README.md (HuggingFace Spaces)
"""
import streamlit as st
import numpy as np
import joblib
import os

st.set_page_config(page_title="Classificateur de tickets", page_icon="🎫", layout="centered")

# ---------------------------------------------------------------------------
# Réponses-types suggérées par catégorie (personnalisez-les)
# ---------------------------------------------------------------------------
REPONSES_TYPES = {
    "Facturation & Paiement": (
        "Bonjour, nous avons bien reçu votre demande concernant votre facturation. "
        "Notre équipe comptabilité va vérifier votre dossier sous 48h et vous recontacter "
        "avec le détail des prélèvements concernés."
    ),
    "Livraison & Commande": (
        "Bonjour, nous sommes désolés pour ce désagrément lié à votre commande. "
        "Nous transmettons votre demande à notre service logistique qui va vérifier "
        "le statut de votre colis et revenir vers vous sous 24h."
    ),
    "Retour & Remboursement": (
        "Bonjour, votre demande de retour/remboursement a bien été enregistrée. "
        "Vous recevrez sous peu un email avec l'étiquette de retour prépayée et "
        "les modalités de remboursement."
    ),
    "Support technique / Bug": (
        "Bonjour, merci de nous avoir signalé ce problème technique. Notre équipe "
        "technique a été informée et investigue. Pourriez-vous nous préciser votre "
        "appareil et la version de l'application pour accélérer le diagnostic ?"
    ),
    "Question générale / Autre": (
        "Bonjour, merci pour votre message. Vous trouverez de nombreuses réponses dans "
        "notre centre d'aide en ligne. Un conseiller reviendra vers vous si besoin "
        "de précisions complémentaires."
    ),
}

CATEGORY_COLORS = {
    "Facturation & Paiement": "#e07a5f",
    "Livraison & Commande": "#3d5a80",
    "Retour & Remboursement": "#81b29a",
    "Support technique / Bug": "#f2cc8f",
    "Question générale / Autre": "#9381ff",
}


# ---------------------------------------------------------------------------
# Chargement des modèles (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_baseline_model():
    """Charge le pipeline scikit-learn (TF-IDF + LinearSVC)."""
    path = "models/baseline_pipeline.joblib"
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_resource
def load_bert_model():
    """Charge le modèle DistilBERT fine-tuné, si disponible."""
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        model_path = "./distilbert-tickets-final"
        # ou un modèle poussé sur le Hub : "votre-pseudo/distilbert-tickets-fr"
        if not os.path.exists(model_path):
            return None, None
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


def predict_baseline(pipeline, text):
    """Retourne (catégorie prédite, dict de scores de confiance approximatifs)."""
    pred = pipeline.predict([text])[0]
    # LinearSVC n'a pas predict_proba nativement -> on utilise decision_function
    # normalisée en pseudo-probabilités (softmax) pour l'affichage.
    scores = pipeline.decision_function([text])[0]
    exp_scores = np.exp(scores - np.max(scores))
    probs = exp_scores / exp_scores.sum()
    classes = pipeline.named_steps["clf"].classes_
    proba_dict = dict(zip(classes, probs))
    return pred, proba_dict


def predict_bert(tokenizer, model, text):
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].numpy()
    id2label = model.config.id2label
    proba_dict = {id2label[i]: float(p) for i, p in enumerate(probs)}
    pred = max(proba_dict, key=proba_dict.get)
    return pred, proba_dict


def top_influential_words(pipeline, text, pred_label, top_n=8):
    """Mots du texte les plus influents pour la classe prédite (baseline uniquement),
    utilisés pour l'explicabilité demandée dans l'énoncé."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    class_idx = classes.index(pred_label)

    X = tfidf.transform([text])
    feature_names = np.array(tfidf.get_feature_names_out())
    nz = X.nonzero()[1]
    contributions = X[0, nz].toarray().flatten() * clf.coef_[class_idx][nz]
    order = np.argsort(contributions)[::-1][:top_n]
    words = feature_names[nz][order]
    weights = contributions[order]
    return list(zip(words, weights))


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.title("🎫 Classificateur de tickets de service client")
st.caption(
    "TP10 — Projet Final NLP — Sujet C. Collez un e-mail ou un ticket client, "
    "l'application prédit sa catégorie, affiche la confiance, explique les mots "
    "les plus influents et suggère une réponse-type."
)

baseline_pipeline = load_baseline_model()
tokenizer, bert_model = load_bert_model()

available_models = []
if baseline_pipeline is not None:
    available_models.append("Baseline (TF-IDF + LinearSVC)")
if tokenizer is not None and bert_model is not None:
    available_models.append("DistilBERT fine-tuné")

if not available_models:
    st.error(
        "⚠️ Aucun modèle trouvé. Entraînez-les d'abord via le notebook "
        "`TP10_Projet_Classificateur_Tickets.ipynb`, puis :\n\n"
        "- sauvegardez le pipeline baseline dans `models/baseline_pipeline.joblib`\n"
        "- sauvegardez DistilBERT dans `./distilbert-tickets-final/`\n\n"
        "Voir le README pour le détail."
    )
    st.stop()

model_choice = st.selectbox("Modèle à utiliser :", available_models)

example_tickets = [
    "— Choisir un exemple —",
    "Bonjour, j'ai été prélevé deux fois pour mon abonnement ce mois-ci, pouvez-vous vérifier ?",
    "Mon colis devait arriver hier et je n'ai toujours rien reçu, où en est le suivi ?",
    "Le produit reçu est cassé, je veux un remboursement complet.",
    "L'application plante à chaque fois que j'essaie de me connecter depuis ce matin.",
    "Bonjour, quels sont vos horaires d'ouverture du service client ?",
]
example = st.selectbox("Ou testez un exemple :", example_tickets)

default_text = "" if example == example_tickets[0] else example
text = st.text_area("Texte du ticket / e-mail :", value=default_text, height=150,
                     placeholder="Collez ici le message du client...")

if st.button("Classer le ticket", type="primary") and text.strip():
    with st.spinner("Analyse en cours..."):
        if model_choice.startswith("Baseline"):
            pred, proba_dict = predict_baseline(baseline_pipeline, text)
        else:
            pred, proba_dict = predict_bert(tokenizer, bert_model, text)

    confidence = proba_dict[pred]
    color = CATEGORY_COLORS.get(pred, "#333333")

    st.markdown(
        f"""
        <div style="padding:1rem; border-radius:10px; background-color:{color}22;
                     border-left: 6px solid {color};">
            <h3 style="margin:0;">Catégorie prédite : {pred}</h3>
            <p style="margin:0;">Confiance : <b>{confidence*100:.1f}%</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Répartition des scores par catégorie")
    sorted_probs = dict(sorted(proba_dict.items(), key=lambda x: -x[1]))
    st.bar_chart(sorted_probs)

    if model_choice.startswith("Baseline"):
        st.subheader("Mots les plus influents dans la décision")
        words = top_influential_words(baseline_pipeline, text, pred)
        if words:
            for w, weight in words:
                bar_len = max(int(abs(weight) * 20), 1)
                sign = "🟢" if weight > 0 else "🔴"
                st.write(f"{sign} `{w}` — poids {weight:.3f}")
        else:
            st.write("Aucun mot du vocabulaire TF-IDF détecté dans ce texte.")
    else:
        st.info(
            "ℹ️ L'explicabilité par mots-clés (poids TF-IDF) n'est disponible que pour "
            "le modèle baseline. Pour DistilBERT, une piste d'amélioration serait "
            "d'intégrer SHAP ou l'attention du modèle."
        )

    st.subheader("💬 Réponse-type suggérée")
    st.text_area("À adapter avant envoi :", value=REPONSES_TYPES.get(pred, ""), height=120)

elif text.strip() == "":
    st.info("Collez un message client ci-dessus, ou choisissez un exemple, puis cliquez sur *Classer le ticket*.")

st.divider()
st.caption(
    "Projet réalisé dans le cadre du TP10 — Projet Final NLP. "
    "⚠️ Modèles entraînés sur un jeu de données semi-synthétique — voir le notebook, "
    "section 6 (Limites), pour une analyse honnête des biais et de la généralisation attendue."
)
