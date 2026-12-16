# Contrôles de sécurité du logiciel OCR

Ce guide rassemble les vérifications reproductibles pour OpenSSF Baseline. Les fiches [niveau 1](https://www.bestpractices.dev/en/projects/18114/baseline-1), [niveau 2](https://www.bestpractices.dev/en/projects/18114/baseline-2) et [niveau 3](https://www.bestpractices.dev/en/projects/18114/baseline-3) indiquent l’avancement de l’autoévaluation. Le [workflow Scorecard](../.github/workflows/scorecard.yml) mesure séparément les pratiques du dépôt sur la branche principale, à chaque intégration et chaque semaine.

## Contrôles de niveau 3

- [Versions prises en charge et fin du support](../SECURITY.md#support-des-versions) et [gestion des secrets](../SECURITY.md#gestion-des-secrets-et-des-identifiants).
- [Examen des accès](../GOVERNANCE.md#examen-avant-extension-des-droits) et [politique de tests](../CONTRIBUTING.md#quand-exécuter-les-tests).
- [Modèle de menaces](threat-model.md) et [seuils de sécurité, décisions VEX et périmètre des distributions](security-checks.md).

## Vérifier une version publiée

Le relevé du 16 décembre 2026 concerne les versions V9 à V13. Pour passer d’un fichier téléchargé à son contexte d’utilisation, consultez les documents suivants.

- [Vérifier les 66 pièces jointes et les signatures](release-verification.md#inventaire-complémentaire-du-16-décembre-2026).
- [Identifier les acteurs et les flux](architecture-security.md#acteurs-et-déroulement), les [interfaces externes](interfaces.md) et les [risques évalués](architecture-security.md#évaluation-de-sécurité).
- [Reconstituer l’environnement](#construire-et-vérifier-le-logiciel) et [suivre les dépendances](#politique-de-gestion-des-dépendances).
- [Consulter les accès et responsabilités](../GOVERNANCE.md#accès-aux-ressources-sensibles), les [conditions de contribution](../CONTRIBUTING.md) et les [avis de sécurité](../SECURITY.md#avis-publics).

Les procédures de maintenance décrivent le dépôt à la date du relevé. Pour reproduire une expérience historique, utilisez le commit et les paramètres de la version indiquée.

## Accès et contributions

Le [dépôt public](https://github.com/IX-World/OCR-AJAMI-Hausa) est l’unique dépôt de développement du logiciel. Il conserve [l’historique des auteurs et des changements](https://github.com/IX-World/OCR-AJAMI-Hausa/commits/main/). Le propriétaire invite les collaborateurs individuellement selon les [responsabilités documentées](../GOVERNANCE.md). Pour chaque compte ayant des droits d’écriture, vérifier l’activation de l’authentification multifacteur au moment de l’attribution des droits et lors des revues d’accès. Ne jamais communiquer de code de connexion ni de récupération.

La [règle de protection](https://github.com/IX-World/OCR-AJAMI-Hausa/rules/29436117) exige une pull request pour toute modification de `main`, sans exception de compte. Les suppressions et les envois forcés sont bloqués. La branche doit être à jour, les tests CPU, les deux analyses CodeQL et les [contrôles des dépendances](security-checks.md) doivent réussir, et le dernier envoi doit recevoir une [approbation indépendante](../GOVERNANCE.md#revue-avant-intégration). Les avis obsolètes sont invalidés. Pour vérifier les contraintes actives, exécuter `gh api repos/IX-World/OCR-AJAMI-Hausa/rules/branches/main` et examiner `pull_request`, `required_status_checks`, `code_scanning`, `deletion` et `non_fast_forward`.

Utilisez les [issues](https://github.com/IX-World/OCR-AJAMI-Hausa/issues) pour discuter d’un changement ou signaler un défaut selon le [guide de contribution](../CONTRIBUTING.md). Pour une vulnérabilité, contactez les mainteneurs par le [canal privé](../SECURITY.md).

## Politique de gestion des dépendances

**Sélection.** Pour ajouter une bibliothèque ou une action, expliquer dans la PR le besoin qui justifie son ajout. Vérifier le nom du paquet auprès du projet amont, sa licence, son entretien, les avis de sécurité connus, ses dépendances transitives et sa compatibilité avec Python 3.12 ou le runner concerné. Préférer la bibliothèque standard lorsqu’elle suffit.

**Acquisition.** Installer les paquets Python avec `python -m pip` depuis PyPI et PyTorch CPU depuis son [index officiel](https://download.pytorch.org/whl/cpu). Fixer la version dans le [manifeste de l’environnement](#dépendances-python-directes) ou dans la commande du workflow, y compris pour les outils de publication. Pour les actions GitHub, vérifier que le SHA complet correspond à la version retenue dans le dépôt amont et le conserver dans le workflow.

**Suivi.** Les manifestes fixent des versions directes, sans verrouiller toutes les dépendances transitives. L’[audit Python](../.github/workflows/dependency-audit.yml) relève avec `pip freeze` les versions résolues dans deux environnements séparés, puis les vérifie avec `pip-audit` et OSV sur chaque PR vers `main`, après intégration, le lundi et sur demande. Pour chaque alerte, identifier les environnements affectés, examiner le correctif ou la possibilité de retirer la dépendance, puis retester la modification en PR. Traiter les vulnérabilités non divulguées selon la [politique de sécurité](../SECURITY.md).

[Dependabot](../.github/dependabot.yml) examine chaque lundi les actions et les fichiers de dépendances Python de la racine. Il regroupe les correctifs et les versions mineures par écosystème et limite à deux les PR de version ouvertes pour chacun. Les propositions restent soumises à une décision humaine. Vérifier les SHA des actions, puis tester séparément les environnements CPU OCR et V13 qui utilisent des versions différentes de `huggingface_hub`. Les installations Python écrites directement dans les commandes des workflows restent à suivre manuellement.

## CI et publication

[CodeQL](../.github/workflows/codeql.yml) analyse séparément les sources Python et les workflows GitHub Actions lors des pull requests vers `main`, après intégration et chaque mercredi. Les résultats sont envoyés à GitHub Code Scanning. Cette analyse statique ne lance ni entraînement ni publication de modèle.

Les [tests CPU](../.github/workflows/tests.yml) et les [audits de dépendances](../.github/workflows/dependency-audit.yml) exécutés sur les contributions ont accès au contenu en lecture. Ils ne reçoivent aucun secret de publication. Les actions sont référencées par leur commit. GitHub Secret Scanning et la protection des envois sont activés. Ces contrôles détectent les formats de secrets pris en charge. Relire le diff avant de proposer un changement.

Les publications manuelles [V10 historique](../.github/workflows/publish-v10.yml) et [modèles groupés](../.github/workflows/publish-hausa-model.yml) s’exécutent depuis `main` du dépôt officiel. Le jeton Hugging Face est réservé à l’étape de publication. Pour les modèles groupés, le [contrôle des paramètres](../.github/scripts/check_publication.py) associe au tag une seule archive et une destination référencée. Le workflow compare son empreinte au manifeste de la branche principale avant l’extraction.

Pour une nouvelle version groupée, ajouter par PR le fichier `release-checksums/<tag>/SHA256SUMS` et la destination `repo` pour la clé `hf-vN` dans [l’inventaire](../release-checksums/huggingface-revisions.json) avant d’exécuter le workflow. Une fois la publication vérifiée, renseigner la révision et le nombre de fichiers avant de signer cet instantané. Le [guide de vérification](release-verification.md) décrit les contrôles de signature.

## Distribution

Les [releases GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/releases), les [instantanés de modèles Hugging Face](../release-checksums/huggingface-revisions.json) et [l’archive logicielle V12 sur Zenodo](https://doi.org/10.5281/zenodo.25163095) sont servis en HTTPS. Les copies de code y documentent les expériences correspondantes. Voir la [licence du logiciel](../README.md#licence-du-logiciel) et la [notice V9 à V13](../release-checksums/LICENSE.txt) pour distinguer le code original d’APEX des données, des poids et des éléments tiers.

Les sources Python et les scripts sont versionnés sous forme de texte. Les images et le PDF du corpus sont des médias. Le [checkpoint V10](../models/v10/README.md) contient les données du modèle. Pour contrôler le fichier avant toute utilisation, comparer son SHA-256 à [l’empreinte attendue](../models/v10/checkpoint_sha256.txt) puis examiner son répertoire ZIP avec `python -m zipfile -l models/v10/best_cer_v10.pt`. Le [script d’inférence](../models/v10/predict.py) charge les poids sur CPU avec `weights_only=True`. Utiliser uniquement une copie de provenance vérifiée.

## Dépendances Python directes

| Usage | Bibliothèques et installation |
| --- | --- |
| OCR et tests CPU | Pillow, NumPy, huggingface_hub et setuptools dans [requirements-hausa.txt](../requirements-hausa.txt). PyTorch est installé séparément selon le [guide CPU](../README.md#démarrer-en-local). |
| Publication GitHub et tests associés | Le client HTTP `httpx` est importé directement et installé avec huggingface_hub. Le script de publication utilise un jeton d’environnement ou Git Credential Manager. Le workflow de téléchargement utilise GitHub CLI. |
| Courbes facultatives | Installer `matplotlib` dans l’environnement de génération des graphiques PNG. |
| Cibles sémantiques V13 | Environnement séparé avec Transformers, SentencePiece, tokenizers, protobuf, safetensors, NumPy, setuptools et huggingface_hub dans [requirements-v13-semantic.txt](../requirements-v13-semantic.txt), avec PyTorch et Pillow selon le [guide V13](../README_V13.md). |
| Vérifications | Ruff et Coverage.py pour les tests. Les versions et commandes figurent dans [la CI](../.github/workflows/tests.yml). Les deux environnements CPU sont contrôlés par [pip-audit et OSV](../.github/workflows/dependency-audit.yml). |

## Construire et vérifier le logiciel

Les scripts Python s’exécutent directement depuis les sources. Pour reproduire le parcours CPU de la CI sous Ubuntu 24.04 x86-64, utiliser Git, Bash et CPython 3.12 avec `venv` et `pip`. PyTorch fournit le moteur de calcul. Ce parcours ne demande ni SDK CUDA, ni GPU, ni poids préentraînés, ni compte de publication. Les téléchargements nécessitent un accès réseau.

```bash
git clone --filter=blob:none --sparse https://github.com/IX-World/OCR-AJAMI-Hausa.git
cd OCR-AJAMI-Hausa
git sparse-checkout set .github/scripts hausa_ocr configs tests
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hausa.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip check
(
  export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  python -m unittest discover -s tests -p "test_*.py" &&
  python tests/synthetic_roundtrip.py
)
```

Noter le commit affiché. Les deux commandes de test doivent terminer avec `OK`. Le parcours synthétique entraîne un petit modèle sur des images générées, vérifie la reprise et l’évaluation, puis contrôle que ces résultats ne peuvent pas être publiés comme mesures du corpus. Pour exécuter Ruff et mesurer la couverture, reprendre les commandes du [workflow de tests](../.github/workflows/tests.yml).

### Préparation sémantique V13 facultative

Depuis la même racine, créer un deuxième environnement pour Transformers et la version de `huggingface_hub` propre à V13. Le contrôle `--help` vérifie le chargement du script sans télécharger l’encodeur. La [préparation des cibles V13](../README_V13.md) nécessite ensuite le protocole et les données d’entraînement.

```bash
python3.12 -m venv .venv-v13
.venv-v13/bin/python -m pip install --only-binary=:all: -r requirements-v13-semantic.txt Pillow==13.0.0
.venv-v13/bin/python -m pip install --only-binary=:all: torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv-v13/bin/python -m pip check
.venv-v13/bin/python prepare_v13_semantics.py --help
```

### Créer une archive locale de modèle

Pour une expérience groupée déjà entraînée et évaluée, remplacer les chemins d’exemple et choisir une destination et une archive ZIP encore inexistantes. Exécuter uniquement la ligne correspondant à la version avec l’environnement OCR actif. Les scripts [de conditionnement](../publish_hausa.py) et [V13](../publish_v13.py) créent le dossier, son manifeste SHA-256 et l’archive ZIP sans envoi à un service externe.

```bash
# Exemple V12
python publish_hausa.py package --run /chemin/run-v12 --destination ./modele-v12
# Exemple V13 avec les cibles du jeu d’entraînement
python publish_v13.py --run /chemin/run-v13 --semantics /chemin/cibles-v13 --destination ./modele-v13
```
