# Prise en main, architecture et sécurité de l’OCR

## Prise en main sur CPU

Installez Git et Python 3.12. Clonez le dépôt et installez les dépendances dans un environnement virtuel en suivant le [démarrage local](../README.md#démarrer-en-local), qui donne les commandes pour Linux et Windows. Depuis la racine du clone, avec l’environnement activé, lancez le parcours de vérification suivant.

```sh
python tests/synthetic_roundtrip.py
```

Le script génère six images, entraîne un modèle sur CPU, reprend cet entraînement et vérifie l’évaluation et le refus de publier ces données de test. Il nettoie ses fichiers temporaires sous `tests/`. La dernière ligne affiche ce résultat.

```text
Synthetic train, resume, test-only, fine tuning, version guard and publication rejection: OK
```

Le [guide des commandes](../README.md#quick-reference-in-english) présente le téléchargement du corpus, la création du protocole et l’entraînement sur des données de recherche. Pour utiliser un manuscrit ou des transcriptions, vérifiez les [conditions du corpus](../Hausa_repo_nouveau/README.md).

## Mise à jour et reprise d’expériences

- Pour mettre à jour le code, relevez le commit actuel avec `git rev-parse HEAD`. Depuis une copie de travail propre sur `main`, utilisez `git pull --ff-only`, recréez un environnement virtuel avec les dépendances décrites dans le README puis exécutez le parcours CPU. Pour retirer l’installation locale, désactivez l’environnement et retirez le dossier dédié au clone.
- Gardez les dossiers de résultats et jeux de données dans un emplacement distinct de l’installation. Pour reproduire une expérience, reprenez le code à la révision indiquée dans ses métadonnées, ainsi que son protocole, son vocabulaire et les dépendances enregistrées.
- Pour poursuivre V12, conservez la même version du modèle et le même protocole. Avec le [guide V9 à V12](../README_HAUSA_GROUPED_20261016.md), `--resume` utilise le dernier checkpoint du même dossier et `--test-only` charge son meilleur checkpoint pour le réévaluer.
- Pour essayer V13, préparez les cibles sémantiques et un nouveau dossier de résultats en suivant [la recette V13](../README_V13.md). Pour V14, utilisez [la recette V14](../README_V14.md) et le checkpoint V12 prévu comme point de départ. Conservez les sorties des expériences précédentes pour comparer les résultats.

## Architecture

| Composant | Entrées et sorties |
| --- | --- |
| Acquisition | [Le téléchargeur](../download_hausa_latest.py) résout une révision du corpus haoussa Hugging Face, télécharge cette révision et produit un rapport local sur les fichiers et métadonnées. |
| Protocole | [La préparation](../prepare_hausa.py) lit les images annotées et produit un vocabulaire et des partitions. [La préparation groupée](../prepare_hausa_grouped.py) utilise un protocole de base et sépare les groupes de provenance. Le vocabulaire est construit à partir de la partition d’entraînement. |
| Entraînement et évaluation | [Le programme d’entraînement](../train_hausa.py) utilise les partitions et les modules [`hausa_ocr/`](../hausa_ocr/) pour charger les images, entraîner le réseau et calculer les scores CER et WER. Il produit les checkpoints, prédictions et rapports d’évaluation. |
| Publication | [Le script de publication](../publish_hausa.py) contrôle la structure du paquet, le protocole et les empreintes des fichiers. Les workflows de publication se lancent manuellement avec les droits du dépôt et un jeton Hugging Face dédié. |

## Acteurs et déroulement

L’OCR s’exécute sous le compte local de la personne qui lance la commande. Le système sépare la production des résultats, leur diffusion et leur réutilisation. L’[inventaire des interfaces V9 à V13](interfaces.md) précise les fichiers, arguments et services concernés.

1. **Responsable du corpus et équipe de recherche.** Le premier publie les images, transcriptions et indications de provenance. L’équipe choisit la révision, examine le rapport de téléchargement et les entrées en quarantaine, puis fixe les partitions. La validation sert au choix du modèle. La partition de test sert à l’évaluation finale.
2. **Opérateur d’entraînement.** Il choisit le protocole et la version, puis lance ou reprend le calcul. Pour V13, il prépare en local les cibles d’AfriBERTa à partir des références d’entraînement. Le réseau OCR enregistre son état, le meilleur checkpoint et les mesures. L’opérateur peut relancer l’évaluation et vérifier la séparation des sources avec [l’audit du run](../audit_hausa_run.py).
3. **Contributeur, relecteur et CI.** Le contributeur propose une modification par pull request. GitHub Actions exécute les contrôles du dépôt. Le relecteur examine les changements, les résultats et les permissions, puis un mainteneur décide de l’intégration selon les [règles de contribution](../CONTRIBUTING.md) et les [protections de branche](openssf-baseline.md).
4. **Mainteneur chargé de la diffusion.** Il vérifie les droits sur les données et le contenu du paquet avant tout envoi public. Il choisit le tag GitHub et la destination du modèle. Les workflows manuels permettent de publier sur Hugging Face et de signer des sommes de contrôle avec Cosign. L’archive du logiciel V12 dispose aussi d’un [dépôt Zenodo](https://doi.org/10.5281/zenodo.25163095). Une évaluation locale ne déclenche aucune publication.
5. **Utilisateur des résultats.** Il choisit une version, contrôle la provenance et les empreintes, puis évalue le modèle ou transcrit une ligne avec un outil compatible. Il compare le texte obtenu à l’image avant de l’utiliser. Il peut signaler une erreur ordinaire via les issues. Pour un risque de sécurité, il contacte les mainteneurs en privé selon [SECURITY.md](../SECURITY.md). La [gouvernance](../GOVERNANCE.md) précise les responsabilités de maintenance et la relève.

## Sécurité attendue

Utilisez les commandes de recherche dans un environnement local dédié, avec des images et des annotations provenant d’un corpus identifié et dont vous avez les droits. Traitez les résultats et les transcriptions comme des fichiers de recherche à protéger selon leur contenu et leur licence.

Chargez uniquement les checkpoints issus d’un entraînement que vous contrôlez ou d’une publication dont vous avez vérifié la provenance. Les commandes d’entraînement maintenues et l’inférence V13 chargent les tenseurs et métadonnées compatibles avec le mode restreint de PyTorch. Certaines versions historiques utilisent un autre mode. Vérifiez le checkpoint et le manifeste auprès d’une source de confiance avant le chargement. Les empreintes servent à vérifier l’intégrité des fichiers. La provenance dépend de la référence de publication et d’une source d’empreintes indépendante de tout fichier non fiable.

Exécutez l’OCR sans privilèges administrateur. Pour analyser des entrées reçues de tiers, utilisez un environnement isolé sans secrets ni accès aux données sensibles. Les commandes de recherche sont conçues pour des corpus et modèles de confiance. Elles doivent être isolées pour des entrées reçues de tiers. Pour le CLI d’inférence V13, l’image est rejetée si sa largeur dépasse 16 384 pixels après mise à hauteur de 96 pixels ou si Pillow détecte un nombre excessif de pixels. Le code Python provient de la distribution du programme. Le dossier passé à --model-dir fournit uniquement les données d’inférence.

Pour les versions GitHub qui fournissent un manifeste signé, suivez le [guide de vérification des releases](release-verification.md) pour vérifier son identité et les empreintes des fichiers.

## Surveillance des dépendances

Le [workflow d’audit OSV](../.github/workflows/dependency-audit.yml) examine les dépendances installées du parcours CPU en CI. Il s’exécute aux changements des manifestes et chaque semaine. Les mainteneurs examinent les avis, vérifient les usages touchés et testent les mises à jour avec le parcours CPU.

Le même workflow résout et examine chaque semaine les dépendances directes et transitives de la [préparation V13 sur CPU](../requirements-v13-semantic.txt). L’audit s’exécute aussi lors d’une modification des dépendances ou de l’entrée de préparation. La révision du run V13 publié conserve les versions historiques utilisées pour ses résultats.

## Validation des fichiers entrants

- Les partitions train, validation et test contrôlent les noms PNG, les dimensions déclarées et la provenance. La préparation et l’entraînement résolvent chaque image sous le dossier de sa partition. La préparation attend un PNG décodable et borne la largeur de ligne OCR.
- L’inférence V13 contrôle les empreintes des fichiers, la structure du vocabulaire et du split, le contexte documentaire et les dimensions de l’image avant de charger le checkpoint.
- La publication contrôle les noms et tailles des entrées ZIP, les empreintes déclarées et les collisions de chemins. Les sources d’entraînement et d’évaluation utilisées pour le paquet doivent rester dans leur dossier, avec des fichiers ordinaires.

Les contrôles sont exercés sur des entrées synthétiques dans [les tests du protocole](../tests/test_hausa_protocol.py), [les tests d’inférence V13](../tests/test_infer_v13.py) et [les tests de préparation des releases](../tests/test_ocr_release_tools.py).

## Dossier d’assurance

| Frontière de confiance | Risque | Contrôle en place et preuve |
| --- | --- | --- |
| Corpus distant → expérience locale | Révision flottante, fichier manquant, mélange entre groupes d’entraînement et de test. | [Le téléchargeur](../download_hausa_latest.py) fixe la révision résolue et contrôle la présence des fichiers déclarés. [Le protocole](../hausa_ocr/protocol.py) vérifie la séparation des partitions, y compris les groupes pour les expériences qui l’exigent. Les contrôles sont exercés par [les tests du protocole](../tests/test_hausa_protocol.py). |
| Checkpoint local → processus Python | Exécution de code via un objet sérialisé ou reprise incompatible. | La procédure exige une provenance de confiance. [L’entraînement](../train_hausa.py) charge le checkpoint en mode restreint puis compare ses métadonnées avec celles de l’expérience. Le [CLI V13](../infer_v13.py) contrôle la version, les empreintes, les chemins du manifeste et le contexte avant l’inférence. Le [parcours synthétique](../tests/synthetic_roundtrip.py) couvre la reprise et le refus d’initialiser un modèle d’une version incompatible. Ces contrôles de compatibilité interviennent après le chargement. |
| Contribution GitHub → CI | Accès aux identifiants de publication, modification durable d’un artefact ou omission de tests. | [Les tests CI](../.github/workflows/tests.yml) limitent le jeton à la lecture des contenus, désactivent la conservation des identifiants de checkout et utilisent un jeu synthétique. Le jeton Hugging Face est réservé à la [publication manuelle](../.github/workflows/publish-hausa-model.yml). [Ruff](../ruff.toml) vérifie plusieurs familles d’erreurs Python et règles de sécurité. |
| Paquet local → publication distante | Publication incomplète, mélange de fichiers ou changement d’un artefact après évaluation. | [Le script de publication](../publish_hausa.py) recoupe les fichiers avec le manifeste et les résultats enregistrés, vérifie les empreintes SHA-256 locales et contrôle la révision reçue après téléversement. [L’extracteur du workflow](../.github/scripts/unpack_hausa.py) impose une archive ZIP unique, limite sa taille déclarée et refuse les entrées qui ont un nom interdit, un type non standard ou un chemin en conflit avant de créer le dossier de destination. Le [parcours synthétique](../tests/synthetic_roundtrip.py) vérifie le refus de publier une expérience synthétique comme un résultat de recherche. |

Les contrôles ci-dessus justifient le parcours de recherche documenté. La robustesse face à des images ou modèles hostiles requiert des contrôles supplémentaires avant tout service exposé au public. Pour signaler une vulnérabilité, utilisez la [politique de sécurité](../SECURITY.md).

## Évaluation de sécurité

Évaluation documentaire du 16 décembre 2026 pour les usages de recherche V9 à V13. Elle s’appuie sur les interfaces publiées, les chemins de traitement du code maintenu et les contrôles cités ci-dessus. Elle ne comporte ni audit indépendant ni exécution des archives historiques. Les protections ajoutées depuis leur publication ne s’appliquent pas rétroactivement à ces archives.

La probabilité décrit l’exposition avant les vérifications indiquées, dans un environnement local dédié. Elle est élevée pour une erreur courante de manipulation, moyenne lorsqu’un changement de données ou de configuration est nécessaire et faible lorsqu’il faut perdre le contrôle d’une source de confiance ou d’un compte. L’impact correspond au dommage plausible en cas d’échec des contrôles. Ces estimations qualitatives ne mesurent pas la fréquence d’incidents.

| Événement et conséquence | Probabilité | Impact | Contrôle, limite et décision |
| --- | --- | --- | --- |
| Réutilisation du mauvais vocabulaire, protocole ou checkpoint entre deux expériences | Élevée, les dossiers des versions se ressemblent | Élevé, résultats publiés non comparables | Séparer les dossiers, vérifier les empreintes et relire le rapport de séparation avant diffusion. La [préparation groupée](../prepare_hausa_grouped.py) regroupe les scribes connus. Des identités inconnues peuvent encore se recouper. |
| Diffusion de transcriptions ou de métadonnées sans autorisation | Moyenne, un nouveau corpus peut changer les droits applicables | Élevé, les copies publiques échappent au contrôle du projet | Examiner le contenu des partitions, CSV de prédictions, annotations et journaux avant tout partage. Les empreintes du paquet ne valident aucun droit. Suspendre l’envoi si le périmètre est incertain. |
| Image disproportionnée ou volume de données supérieur aux ressources de la machine | Moyenne, dimensions et lots variables | Modéré, arrêt du calcul local ou perte de temps de calcul | Les limites du CLI V13 concernent une image. Pour un lot, prévoir des quotas de ressources et réduire la taille des lots. Ne pas étendre ces garanties au [lecteur V10 historique](../models/v10/predict.py). |
| Dépendance ou modèle tiers compromis, avec atteinte possible au poste de recherche | Faible avec des sources identifiées | Critique, exposition des fichiers accessibles au processus | Vérifier les révisions, consulter les audits OSV et isoler le calcul sans secrets. Le chargement restreint ne garantit ni la provenance ni la sûreté de toutes les bibliothèques. Écarter un fichier dont l’origine reste inconnue. |
| Perte de contrôle d’un compte de publication ou d’un workflow privilégié | Faible, accès réservé aux mainteneurs | Critique, diffusion de fichiers altérés à plusieurs utilisateurs | Relire les modifications de workflows et contrôler [identité de signature et empreintes](release-verification.md). Une signature authentifie le workflow et le manifeste dans son périmètre. En cas de doute, suspendre la publication, révoquer les accès concernés et vérifier les fichiers déjà diffusés. |

La confusion entre expériences est le risque le plus probable. La priorité avant diffusion est de vérifier les fichiers et leurs droits, puis de protéger les accès de publication dont la perte affecterait les utilisateurs en aval. Réexaminer ces conclusions en cas de nouveau format, de changement de fournisseur ou d’exposition de l’OCR à des entrées distantes.
