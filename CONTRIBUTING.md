# Contribuer à OCR AJAMI Hausa

Les corrections de documentation, les cas de test et les améliorations du code sont les bienvenus.

## Signaler un problème

Si le problème concerne la sécurité, utilisez la [procédure de signalement privé](SECURITY.md).

[Ouvrez une issue](https://github.com/IX-World/OCR-AJAMI-Hausa/issues/new) avec les informations suivantes.

- Version du projet ou commit, système d’exploitation, versions de Python et de PyTorch.
- Commande exécutée, résultat attendu et résultat observé.
- Exemple minimal, idéalement synthétique, et extrait utile du journal d’exécution.

Utilisez des exemples que vous avez le droit de partager. Retirez les données personnelles et les jetons d’accès des journaux avant de les joindre à une issue.

## Droits sur chaque contribution

À chaque commit, vérifiez que vous avez le droit de proposer le contenu sous les conditions applicables. La [section D.6 des conditions de GitHub](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license) s’applique à chaque ajout au dépôt portant une licence. Elle prévoit que vous disposez des droits nécessaires pour accorder cette licence, sous réserve d’un éventuel accord distinct. Le projet s’appuie sur cet engagement pour le [code sous licence MIT](LICENSES/MIT.txt).

Respectez les notices des tiers. Le corpus, les poids et les articles conservent leurs propres conditions. Avant d’inclure un élément externe, indiquez sa provenance et sa licence dans la PR. En cas de doute, demandez une clarification avant de le déposer.

## Proposer une correction

1. Préparez une branche ou un fork à partir de `main`. Gardez une modification cohérente par pull request.
2. Lancez les [vérifications CPU](README.md#démarrer-en-local) pour les changements de code. Un test synthétique est adapté pour reproduire une régression. Pour une fonctionnalité majeure, ajoutez des tests automatisés couvrant le comportement introduit.
3. Ouvrez une pull request vers `main` et décrivez le problème, la correction et les vérifications effectuées. Si une issue existe, liez-la à votre pull request.

Suivez les conventions des modules voisins, les règles Ruff du dépôt et les [instructions de construction et de test](docs/openssf-baseline.md#construire-et-vérifier-le-logiciel). Ajoutez un cas de régression pour une correction et actualisez les interfaces documentées quand le comportement change. N’incluez ni données réelles non autorisées ni jetons dans les tests.

Le [workflow de tests OCR](https://github.com/IX-World/OCR-AJAMI-Hausa/actions/workflows/tests.yml) publie le résultat de la vérification automatique. Avant la fusion, vérifiez les [conditions de revue et les contrôles requis](GOVERNANCE.md#revue-avant-intégration).

## Contributions scientifiques et logicielles

Pour la génération V12, Idriss Saadallah a mené le développement du logiciel et les expérimentations OCR. Samy Ouzerrout a contribué au modèle et à l’inférence. Ces précisions sur leur travail en 2026 complètent la [liste des six auteurs du logiciel V12](https://doi.org/10.5281/zenodo.25163095) et l’[étude de reconnaissance et d’analyse des erreurs](https://openreview.net/forum?id=v3tQ0MlN0o).

## Première contribution

Consultez les [tâches accessibles pour débuter](https://github.com/IX-World/OCR-AJAMI-Hausa/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22). Par exemple, [documenter le contrôle SHA-256 sous PowerShell](https://github.com/IX-World/OCR-AJAMI-Hausa/issues/25) ou [illustrer les taux d’erreur OCR](https://github.com/IX-World/OCR-AJAMI-Hausa/issues/26). Chaque tâche précise ce que le relecteur doit pouvoir vérifier sans GPU ni corpus.

## Quand exécuter les tests

Pour toute PR vers `main`, la CI lance la suite CPU, le parcours synthétique, le fuzzing, CodeQL et les [contrôles des dépendances](docs/security-checks.md). Les tests CPU et le parcours synthétique sont rejoués après intégration. Pour lancer la suite manuellement sur GitHub, ouvrir **Actions → Tests OCR → Run workflow**, sélectionner la branche et contrôler le SHA du résultat.

Avant de demander une revue, suivez le [guide CPU](docs/openssf-baseline.md#construire-et-vérifier-le-logiciel) depuis la racine du dépôt. La commande `python -m unittest discover -s tests -p "test_*.py"` vérifie les composants et les cas de régression. La commande `python tests/synthetic_roundtrip.py` vérifie l’entraînement, la reprise, l’évaluation et le refus de publication de données fictives. Attendez la mention `OK` pour les deux. En CI, Ruff doit réussir et les tests doivent couvrir au moins 90 % des instructions Python et 80 % des branches. Ces deux seuils sont vérifiés séparément sur les valeurs non arrondies. En cas d’échec, examiner la première étape concernée dans Actions, reproduire le cas et relancer les contrôles après correction.

Toute modification majeure doit ajouter ou actualiser un test automatisé dans la même PR. Sont notamment majeurs un nouveau comportement utilisateur, un changement de format, de protocole d’évaluation, de modèle, d’autorisation ou de publication. Couvrir un cas attendu et une entrée invalide ou un cas limite. Ajouter une vérification de bout en bout si plusieurs composants interagissent. Utiliser des exemples synthétiques et indiquer dans la PR les tests qui démontrent le comportement.

## Tests génératifs de l’OCR

Les [propriétés OCR](tests/test_ocr_properties.py) comparent la normalisation des transcriptions à une table de correspondance explicite et les probabilités du décodeur CTC à l’énumération de tous les alignements sur quatre pas au maximum. Les cas déterministes font partie de la suite CPU. Ces tests utilisent uniquement des exemples synthétiques, sans poids ni corpus.

Le [workflow Atheris](.github/workflows/fuzzing.yml) exécute 10 000 essais à graine fixe sur les PR et sur `main`, puis 100 000 essais avec une nouvelle graine chaque jeudi. Pour reproduire une exécution sous Linux x86-64 avec Python 3.12, depuis la racine dans un environnement virtuel dédié, reprendre la graine et le nombre d’essais du résumé GitHub Actions.

```sh
python -m pip install --only-binary=:all: --no-deps --require-hashes -r tests/requirements-fuzz.txt
PYTHONPATH=. python tests/fuzz_ocr.py -runs=10000 -seed=20261214 -max_len=64
```

En cas d’écart, conserver le cas synthétique minimal qui reproduit la différence et l’ajouter aux tests déterministes avant de corriger le calcul.

## Style Python

Les contributions Python doivent suivre la [PEP 8](https://peps.python.org/pep-0008/). Utilisez quatre espaces pour l’indentation, un module par ligne d’import simple et des noms explicites en `snake_case` pour les fonctions et variables. Attrapez les exceptions précisément. Ruff contrôle en CI les règles de style et de sécurité activées dans [`ruff.toml`](ruff.toml).

Respectez le [code de conduite](CODE_OF_CONDUCT.md). La [gouvernance](GOVERNANCE.md) indique qui traite les contributions et les versions.

## Analyse statique et préparation d’une version

Dans le même environnement Python que les tests, installez et lancez Ruff depuis la racine du dépôt.

```sh
python -m pip install --only-binary=:all: --no-deps ruff==0.17.7
python -m ruff check --no-cache --statistics .
```

Le workflow CPU exécute les tests unitaires et le parcours synthétique à chaque pull request et mise à jour de main. Il publie la couverture des instructions Python et échoue sous 80 % sur le périmètre défini dans [la configuration Coverage.py](.coveragerc).

Pour une correction, ajoutez un test de régression qui exerce le comportement concerné dans la suite automatisée et indiquez son nom dans la pull request. Lorsque le cas dépend de données de recherche, utilisez une fixture synthétique qui reproduit la même propriété.

Les règles sont définies dans [`ruff.toml`](ruff.toml). Les copies historiques du code dans `models/` sont exclues de ce contrôle.

Avant une version majeure, exécutez le [workflow de vérification](https://github.com/IX-World/OCR-AJAMI-Hausa/actions/workflows/tests.yml) sur la branche qui contient le commit candidat. Vérifiez que le journal correspond à ce commit et que l’analyse statique et les tests se terminent avec succès. Corrigez les problèmes confirmés avant la publication.

## Corrections couvertes par des tests de régression

L’historique public du 13 juin au 13 décembre 2026 contient les corrections ci-dessous. La suite CPU couvre ces comportements avec des données synthétiques.

| Correction | Test de régression exécuté en CI |
| --- | --- |
| Préserver les empreintes des fichiers de protocole entre Windows et Linux. [300851e](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/300851e) · [fa6476d](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/fa6476d) | [Stabilité des octets du manifeste](tests/test_hausa_protocol.py#L222) |
| Empêcher le partage d’une source ou d’un copiste entre partitions et utiliser les images admises par le protocole. [a54dc17](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/a54dc17) · [c24c44b](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/c24c44b) | [Séparation des groupes et reconstruction du corpus](tests/test_hausa_protocol.py#L201) |
| Refuser l’initialisation depuis un checkpoint quand une expérience exige une initialisation neuve. [6d3430f](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/6d3430f) | [Contrôle de fresh-start](tests/test_hausa_protocol.py#L116) |
| Récupérer le contexte V13 lorsque le clone local est partiel. [a22a2d6](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/a22a2d6) | [Test de récupération et réinstallation](tests/test_ocr_release_tools.py) |
| Refuser la substitution d’un fichier existant lors d’une publication GitHub. [PR nº 7](https://github.com/IX-World/OCR-AJAMI-Hausa/pull/7) | [Test de reprise et de refus de remplacement](tests/test_ocr_release_tools.py) |
| Refuser les chemins d’archive qui se confondent sous Windows ou qui désignent à la fois un fichier et un dossier. | [Test de préparation de l’archive](tests/test_ocr_release_tools.py) |
