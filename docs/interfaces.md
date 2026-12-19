# Interfaces de l’OCR V9 à V13

Les [releases GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/releases) fournissent des programmes Python à lancer en local et des fichiers de recherche. L’OCR n’expose aucun serveur HTTP. Les échanges se font par arguments de ligne de commande, fichiers, sorties de console et services de distribution. Les modules `hausa_ocr/` sont internes. Les archives conservent le code de l’expérience. Sur le dépôt actuel, consulter aussi les [instructions d’installation](openssf-baseline.md#construire-et-vérifier-le-logiciel) et [l’évaluation de sécurité](architecture-security.md#évaluation-de-sécurité).

## Réutiliser un résultat

1. Vérifier [la signature et les empreintes](release-verification.md) avant de décompresser dans un espace dédié. Les paquets V9 à V13 contiennent notamment les poids PyTorch `best_cer.pt`, un manifeste, le protocole et les résultats. Les poids dépendent de la version, de la configuration et de l’ordre des caractères. Le corpus se télécharge séparément.
2. V9 à V12 conservent des copies des programmes dans `source/` et `evaluation_source/`. Utiliser le code correspondant au calcul à reproduire. Le format d’entrée est une ligne manuscrite déjà segmentée et sa référence pour une évaluation. Les fichiers de prédictions, les mesures CSV et JSON et les courbes décrivent les sorties. La seconde archive V9 ajoute l’historique détaillé.
3. V13 inclut un programme d’inférence. Dans le dossier de l’archive vérifiée, appeler `python infer_v13.py --image LIGNE.png --source IDENTIFIANT` avec la source documentaire du contexte archivé. Le programme charge le modèle local, décode la ligne et imprime une transcription. `--model-dir`, `--device` et `--threads` règlent le dossier du modèle et le calcul. Voir [le guide V13](../README_V13.md).
4. Le [modèle V10 historique](../models/v10/README.md) possède son propre vocabulaire et un checkpoint distinct. Depuis le dépôt, `python models/v10/predict.py LIGNE.png` écrit la prédiction en sortie standard. L’option `--checkpoint` permet de préciser un fichier compatible. Ne pas substituer les poids de l’expérience groupée.

## Produire et contrôler un modèle

Les commandes ci-dessous indiquent les principales options. Depuis le dossier contenant le programme, utiliser `python NOM.py --help` pour voir les paramètres de la révision retenue. Un échec de lecture, de cohérence ou de validation impose de résoudre l’écart avant de réutiliser les sorties.

| Étape | Entrées | Sorties |
| --- | --- | --- |
| [Téléchargement](../download_hausa_latest.py) | `--revision REV --destination DOSSIER` et accès HTTPS au corpus Hugging Face | Copie locale du corpus à la révision demandée et rapport de téléchargement |
| [Préparation](../prepare_hausa.py) et [groupement](../prepare_hausa_grouped.py) | `--dataset DOSSIER --output PROTOCOLE`, avec `--base-protocol BASE` pour grouper par provenance et `--all-images` pour le corpus complet | Partitions, références, vocabulaire, provenance et contrôles de séparation |
| [Entraînement V9 à V12](../train_hausa.py) | `--version v12 --dataset DOSSIER --protocol PROTOCOLE --output RUN` pour V12. Consulter [la recette groupée](../README_HAUSA_GROUPED_20261016.md) pour les options de chaque version. | Checkpoints PyTorch, historique, prédictions et mesures. `--resume` reprend un calcul compatible, `--test-only` réévalue le meilleur checkpoint de l’expérience. |
| [Préparation V13](../prepare_v13_semantics.py) | `--protocol PROTOCOLE --context CONTEXTE --output CIBLES`, annotations et modèle AfriBERTa téléchargé ou dans le cache | Annotations, manifeste et tenseurs de supervision pour l’entraînement |
| [Entraînement V13](../train_v13.py) | `--dataset DOSSIER --protocol PROTOCOLE --context CONTEXTE --semantics CIBLES --output RUN` | Poids, mesures et fichiers de prédictions |
| [Audit](../audit_hausa_run.py) et historique | `audit_hausa_run.py --run RUN --dataset DOSSIER --output RAPPORT`. Dans les archives enrichies, `training_history.py --run RUN --output DOSSIER` avec `--plots` pour les courbes. | Rapport de contrôle, tables de mesures par époque et courbes si demandées |
| [Décodage V10](../eval_beam_v10_validation.py) | `--run RUN --dataset DOSSIER --output DOSSIER` et largeurs du faisceau | Comparaison des décodages sur la partition de validation |

## Interfaces de distribution

- [Paquets V9 à V12](../publish_hausa.py). La sous-commande `package --run RUN --destination DOSSIER` construit un paquet local. `publish --package DOSSIER --repo DEPOT` envoie les fichiers sur Hugging Face avec les droits du compte de publication. Les [paquets V13](../publish_v13.py) se construisent avec `--run RUN --semantics CIBLES --destination DOSSIER`.
- [GitHub Releases](../publish_github_release.py). Le mainteneur indique le tag, le commit, le titre, le paquet, les notes et le chemin du reçu avec `--tag`, `--commit`, `--title`, `--asset`, `--body-file` et `--receipt`. Le script dialogue avec GitHub et produit un reçu local. Les téléchargements publics se font en HTTPS.
- Les [workflows GitHub Actions](../.github/workflows) exécutent les contrôles de contribution et les publications autorisées. Le service Sigstore fournit la preuve de signature liée au workflow. Les secrets de publication restent dans l’environnement prévu. Les lecteurs obtiennent les modèles par révision sur [Hugging Face](../release-checksums/huggingface-revisions.json) et le [dossier logiciel V12](https://doi.org/10.5281/zenodo.25163095) par DOI sur Zenodo. Les [instructions de vérification](release-verification.md) précisent les noms des fichiers et les preuves de chaque canal.

Mettre à jour cette liste et les risques correspondants à chaque modification d’interface, de format ou de canal de distribution.
