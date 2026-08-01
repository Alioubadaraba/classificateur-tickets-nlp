"""
Génération d'un dataset synthétique de tickets de service client (français).
5 catégories, ~250-300 exemples par catégorie, avec variabilité lexicale
(produits, montants, dates, tons, fautes légères) pour éviter un dataset
trop artificiellement séparable.
"""
import random
import pandas as pd

random.seed(42)

PRODUITS = ["l'abonnement Premium", "la commande #48213", "mon compte", "l'application mobile",
            "le forfait annuel", "la carte de fidélité", "mon dernier achat", "le service Pro",
            "la formule Starter", "le colis n°77410", "la facture de juin", "mon panier"]
NOMS = ["Amadou", "Fatou", "Julien", "Aïcha", "Marc", "Sophie", "Ibrahima", "Claire",
        "Moussa", "Nadia", "Paul", "Khadija", "Thomas", "Léa", "Cheikh"]
MONTANTS = ["49,90€", "12€", "129€", "8,50€", "230€", "15,99€", "76€"]
DATES = ["hier", "le 12 juillet", "la semaine dernière", "ce matin", "il y a deux jours", "lundi"]

# --- 1. Facturation & Paiement --------------------------------------------
facturation_templates = [
    "Bonjour, j'ai été prélevé de {montant} alors que mon abonnement devait être gratuit ce mois-ci. Pouvez-vous vérifier ?",
    "Bonjour, ma carte bancaire a été débitée deux fois pour {produit}, montant total {montant}. Je souhaite un remboursement du doublon.",
    "Je ne comprends pas le montant sur ma dernière facture ({montant}). Pouvez-vous m'expliquer le détail des frais ?",
    "Le paiement de {montant} pour {produit} a échoué {date} mais le montant a quand même été débité de mon compte.",
    "Pouvez-vous m'envoyer une copie de la facture pour {produit} ? Je ne la retrouve pas dans mon espace client.",
    "J'aimerais changer mon moyen de paiement pour {produit}, ma carte actuelle a expiré.",
    "Bonjour, je conteste le prélèvement de {montant} effectué {date}, je n'ai jamais validé cet achat.",
    "Est-il possible d'obtenir un échéancier de paiement pour {montant} restants dus sur {produit} ?",
    "Ma facture indique {montant} de frais supplémentaires que je ne m'explique pas pour {produit}.",
    "Je souhaite résilier {produit} et être remboursé au prorata, le prélèvement de {montant} a déjà eu lieu.",
]

# --- 2. Livraison & Commande ------------------------------------------------
livraison_templates = [
    "Bonjour, {produit} devait arriver {date} mais je n'ai toujours rien reçu. Où en est le suivi ?",
    "Le colis pour {produit} indique 'livré' sur le suivi mais je n'ai rien trouvé dans ma boîte aux lettres.",
    "Puis-je modifier l'adresse de livraison pour {produit}, je viens de déménager ?",
    "J'ai reçu {produit} mais l'emballage était endommagé, le contenu semble abîmé.",
    "Bonjour, je voudrais savoir combien de temps prend la livraison standard pour {produit}.",
    "{produit} a été expédié {date} d'après vos emails mais aucun numéro de suivi ne m'a été communiqué.",
    "Je souhaite annuler {produit} avant expédition, la commande a été passée par erreur.",
    "Le transporteur n'a pas réussi à me livrer {produit}, comment puis-je organiser une nouvelle tentative ?",
    "J'ai commandé deux articles mais je n'ai reçu qu'un seul colis pour {produit}, il en manque un.",
    "Bonjour, est-ce que {produit} peut être livré en point relais plutôt qu'à domicile ?",
]

# --- 3. Retour & Remboursement ---------------------------------------------
retour_templates = [
    "Je souhaite retourner {produit} reçu {date}, la taille ne convient pas. Comment procéder ?",
    "Bonjour, {produit} ne correspond pas à la description, je demande un remboursement intégral.",
    "Où en est mon remboursement de {montant} pour le retour de {produit} envoyé {date} ?",
    "Puis-je échanger {produit} contre un autre modèle plutôt que d'être remboursé ?",
    "J'ai renvoyé {produit} il y a dix jours et je n'ai reçu aucune confirmation de réception de votre part.",
    "Le produit reçu pour {produit} est défectueux dès la sortie de la boîte, je veux un remboursement.",
    "Quelle est la procédure de retour pour {produit} et qui prend en charge les frais de port retour ?",
    "Bonjour, le délai de rétractation pour {produit} est-il encore valable, la commande date {date} ?",
    "J'ai été remboursé de {montant} seulement, alors que le montant payé pour {produit} était différent.",
    "Je conteste le refus de remboursement de {produit}, l'article était bien non conforme.",
]

# --- 4. Support technique / Bug --------------------------------------------
support_templates = [
    "Bonjour, {produit} plante systématiquement dès que j'essaie de me connecter depuis {date}.",
    "L'application affiche une erreur 500 lorsque j'accède à {produit}, pouvez-vous investiguer ?",
    "Je n'arrive plus à me connecter à mon compte, le mot de passe est refusé alors qu'il est correct.",
    "{produit} ne se synchronise plus avec mon téléphone depuis la dernière mise à jour.",
    "Bonjour, j'ai un bug d'affichage sur {produit}, les images ne se chargent pas correctement.",
    "Le bouton de validation ne fonctionne pas sur la page de {produit}, impossible de finaliser.",
    "Depuis {date}, l'export de mes données depuis {produit} génère systématiquement une erreur.",
    "Ma session se déconnecte automatiquement toutes les 5 minutes sur {produit}, c'est très gênant.",
    "Bonjour, l'application mobile crash au démarrage depuis la mise à jour d'hier sur {produit}.",
    "Je reçois un message d'erreur incompréhensible en tentant de modifier {produit}.",
]

# --- 5. Question générale / Autre -------------------------------------------
generale_templates = [
    "Bonjour, quels sont vos horaires d'ouverture du service client ?",
    "Est-ce que {produit} est disponible dans d'autres pays que la France ?",
    "Je souhaite simplement savoir comment fonctionne {produit}, avez-vous un guide ?",
    "Pouvez-vous m'indiquer comment contacter un conseiller par téléphone plutôt que par email ?",
    "Bonjour, je voudrais faire un compliment sur la qualité de {produit}, très satisfait !",
    "Avez-vous prévu des offres spéciales prochainement sur {produit} ?",
    "Je souhaite mettre à jour mes coordonnées personnelles (adresse, téléphone) sur mon compte.",
    "Pouvez-vous me confirmer que mes données personnelles sont bien protégées conformément au RGPD ?",
    "Bonjour, comment puis-je parrainer un ami pour {produit} et obtenir la récompense ?",
    "Je cherche simplement des informations générales sur {produit} avant de me décider.",
]

# --- Exemples "durs" / ambigus, mélangeant du vocabulaire de plusieurs catégories ---
facturation_templates += [
    "Bonjour, je n'ai toujours pas reçu {produit} et en plus j'ai été prélevé de {montant}, je ne comprends plus rien.",
    "Le paiement pour {produit} a été refusé mais l'article a quand même été expédié {date}, est-ce normal ?",
    "Je veux annuler {produit} avant qu'il ne soit livré et être remboursé des {montant} déjà payés.",
]
livraison_templates += [
    "Bonjour, {produit} n'est jamais arrivé et je n'ai reçu aucun remboursement des {montant} payés {date}.",
    "L'application plante quand j'essaie de suivre la livraison de {produit}, impossible de voir où en est ma commande.",
    "J'ai été facturé {montant} pour la livraison de {produit} alors qu'elle devait être gratuite.",
]
retour_templates += [
    "Bonjour, {produit} reçu {date} est défectueux, l'application plante aussi quand j'essaie de signaler le problème.",
    "Le colis pour {produit} est arrivé cassé, je veux savoir si le remboursement inclut les frais de livraison de {montant}.",
    "Je n'arrive pas à me connecter à mon compte pour lancer la procédure de retour de {produit}.",
]
support_templates += [
    "Bonjour, je n'arrive pas à valider le paiement de {montant} pour {produit}, le site plante à chaque tentative.",
    "Impossible de suivre ma commande de {produit}, la page de suivi affiche une erreur technique depuis {date}.",
    "Le formulaire de retour pour {produit} ne se charge pas, j'ai une erreur à chaque clic.",
]
generale_templates += [
    "Bonjour, je voulais des informations sur {produit} mais aussi savoir comment suivre une commande en général.",
    "Pouvez-vous m'expliquer votre politique de remboursement avant que je commande {produit} ?",
    "Bonjour, à qui dois-je écrire pour un problème de facturation urgent concernant {produit} ?",
]

CATEGORIES = {
    "Facturation & Paiement": facturation_templates,
    "Livraison & Commande": livraison_templates,
    "Retour & Remboursement": retour_templates,
    "Support technique / Bug": support_templates,
    "Question générale / Autre": generale_templates,
}

N_PER_CATEGORY = 260

def fill(template):
    return template.format(
        produit=random.choice(PRODUITS),
        montant=random.choice(MONTANTS),
        date=random.choice(DATES),
    )

FILLERS_MID = ["", " Merci de votre aide.", " J'espère une réponse rapide.", " C'est assez urgent pour moi.",
               " Je vous remercie par avance.", " Pouvez-vous me répondre rapidement svp ?", ""]

def maybe_add_signature(text):
    """Ajoute parfois une salutation/signature/formule pour la variabilité, comme de vrais emails."""
    openers = ["", "Bonjour,\n\n", "Madame, Monsieur,\n\n", "Salut,\n\n", "Bonjour à toute l'équipe,\n\n"]
    closers = ["", "\n\nCordialement,\n" + random.choice(NOMS),
               "\n\nMerci d'avance,\n" + random.choice(NOMS),
               "\n\nEn attente de votre retour.",
               "\n\nBien à vous,\n" + random.choice(NOMS)]
    o = random.choice(openers)
    c = random.choice(closers) if random.random() < 0.6 else ""
    mid = random.choice(FILLERS_MID)
    return o + text + mid + c

rows = []
for cat, templates in CATEGORIES.items():
    count = 0
    attempts = 0
    seen_local = set()
    while count < N_PER_CATEGORY and attempts < N_PER_CATEGORY * 30:
        attempts += 1
        t = random.choice(templates)
        text = fill(t)
        if random.random() < 0.8:
            text = maybe_add_signature(text)
        if text in seen_local:
            continue
        seen_local.add(text)
        rows.append({"text": text, "label": cat})
        count += 1

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
# retirer d'éventuels doublons exacts
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

df.to_csv("data/tickets_dataset.csv", index=False)
print(df["label"].value_counts())
print("Total:", len(df))
print(df.head(3))
