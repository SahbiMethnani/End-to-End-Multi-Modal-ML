# Plateforme de Machine Learning multimodale

Ce projet rassemble plusieurs modèles de Machine Learning dans une application interactive. Il permet de tester des prédictions sur des images, des données automobiles et des textes.

## Ce que contient le projet

| Domaine | Fonctionnalité de l’application |
|---|---|
| Images | Classification d’images de fleurs et comparaison de plusieurs modèles |
| Données automobiles | Estimation du prix d’un véhicule à partir de ses caractéristiques |
| Texte anglais | Détection de messages indésirables (spam) |
| Texte arabe | Analyse de sentiment d’un texte arabe |

L’application charge les modèles déjà enregistrés : elle sert à faire des prédictions et ne réentraîne pas les modèles.

## Évolutions apportées

- **Interface modernisée :** apparence plus professionnelle, inspirée des interfaces industrielles et automobiles, avec une navigation simplifiée, des cartes plus lisibles et des graphiques sur fond clair.
- **Vérification des modèles :** avant de charger un fichier modèle `.joblib`, l’application vérifie son empreinte SHA-256 avec `model_artifact_hashes.json`. Cela permet de détecter un fichier manquant ou modifié.
- **Lecture du manifeste corrigée :** le lecteur accepte désormais le BOM UTF-8, ce qui évite les avertissements `JSONDecodeError` lors du chargement des modèles.
- **Téléversement d’images limité :** les images doivent faire au plus 10 Mo et 40 millions de pixels.
- **Erreurs plus sûres :** les messages d’erreur affichés ne révèlent plus le détail interne des exceptions.

> Conservez `model_artifact_hashes.json` à la racine du projet, à côté de `app.py`. Si vous remplacez ou réentraînez un modèle, son empreinte devra être mise à jour dans ce manifeste.

## Lancer l’application sous Windows

Ouvrez PowerShell dans le dossier du projet et exécutez :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit opencv-python joblib numpy pandas plotly scikit-learn pillow
python -m streamlit run app.py
```

Ouvrez ensuite [http://localhost:8501](http://localhost:8501) dans votre navigateur.

Si l’environnement `.venv` existe déjà, activez-le puis lancez directement :

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Si PowerShell bloque l’activation de l’environnement, utilisez directement son interpréteur :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Organisation des fichiers

```text
app.py                              # Point d’entrée Streamlit et sélection de page
showroom_app/
  config.py                         # Chemins des modèles et thème visuel
  components/
    navigation.py                   # Barre latérale et navigation
  pages/
    dashboard.py                    # Accueil showroom
    vehicle_estimation.py           # Estimation automobile
    flower_classification.py        # Classification d’images
    spam_detection.py               # Détection de spam anglais
    arabic_sentiment.py             # Analyse de sentiment arabe
    about.py                        # Informations sur le projet
  utils/
    artifacts.py                    # Chargement et vérification des modèles
    image.py                        # Prétraitement et prédiction d’images
    vehicle.py                      # Prétraitement et estimation automobile
    text.py                         # Prétraitement et analyse de textes
model_artifact_hashes.json          # Empreintes des modèles vérifiées au chargement
Models_Numeric/saved_models/        # Modèles d’estimation de prix automobile
Models_image/modelsssssssssss/      # Modèles et traitements pour les images
Model_Text/models/                  # Modèles de détection de spam anglais
Model_Text/models_arabic_sentiment/ # Modèle d’analyse de sentiment arabe
Model_Text/                         # Données, notebooks et rapport liés au texte
Models_Numeric/                     # Notebook et ressources du projet numérique
Models_image/                       # Notebook et ressources du projet image
used_cars_data.csv                  # Données automobiles
Report/                             # Rapport du projet
README.md                           # Documentation
```

Les notebooks servent à consulter les travaux d’exploration et d’expérimentation. L’application principale se lance avec `streamlit run app.py`.

### Où modifier le code ?

- Pour ajouter ou modifier un écran, travaillez dans le fichier correspondant sous `showroom_app/pages/`.
- Pour changer la navigation ou la barre latérale, utilisez `showroom_app/components/navigation.py`.
- Pour modifier le chargement des modèles, le prétraitement ou les prédictions, utilisez le module correspondant sous `showroom_app/utils/`.
- Pour modifier les chemins des modèles ou le thème général, utilisez `showroom_app/config.py`.
- `app.py` reste volontairement court : il configure Streamlit et affiche la page sélectionnée.

## À noter avant un déploiement

Les fichiers `.joblib` sont des fichiers sérialisés : ne chargez que des modèles provenant d’une source de confiance. La vérification d’empreinte aide à détecter une modification accidentelle ou non autorisée d’un modèle, mais le manifeste doit lui aussi provenir d’une source de confiance. Pour une mise en ligne, configurez également l’authentification, HTTPS et les paramètres de sécurité de l’hébergement Streamlit.
