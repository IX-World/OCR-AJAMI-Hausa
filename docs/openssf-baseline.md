# Contrôles de sécurité du logiciel OCR

Ce guide rassemble les vérifications reproductibles pour la [fiche OpenSSF Baseline 1](https://www.bestpractices.dev/en/projects/18114/baseline-1). La fiche indique l’avancement de l’autoévaluation. Le [workflow Scorecard](../.github/workflows/scorecard.yml) mesure séparément les pratiques du dépôt sur la branche principale, à chaque intégration et chaque semaine.

## Accès et contributions

Le [dépôt public](https://github.com/IX-World/OCR-AJAMI-Hausa) est l’unique dépôt de développement du logiciel. Il conserve [l’historique des auteurs et des changements](https://github.com/IX-World/OCR-AJAMI-Hausa/commits/main/). Le propriétaire invite les collaborateurs individuellement selon les [responsabilités documentées](../GOVERNANCE.md). Pour chaque compte ayant des droits d’écriture, vérifier l’activation de l’authentification multifacteur au moment de l’attribution des droits et lors des revues d’accès. Ne jamais communiquer de code de connexion ni de récupération.

La [règle de protection](https://github.com/IX-World/OCR-AJAMI-Hausa/rules/29436117) exige une pull request pour toute modification de `main`, sans exception de compte. Les suppressions et les envois forcés sont bloqués. La branche doit être à jour, les tests CPU et les deux analyses CodeQL doivent réussir, et le dernier envoi doit recevoir une [approbation indépendante](../GOVERNANCE.md#revue-avant-intégration). Les avis obsolètes sont invalidés. Pour vérifier les contraintes actives, exécuter `gh api repos/IX-World/OCR-AJAMI-Hausa/rules/branches/main` et examiner `pull_request`, `required_status_checks`, `deletion` et `non_fast_forward`.

Utilisez les [issues](https://github.com/IX-World/OCR-AJAMI-Hausa/issues) pour discuter d’un changement ou signaler un défaut selon le [guide de contribution](../CONTRIBUTING.md). Pour une vulnérabilité, contactez les mainteneurs par le [canal privé](../SECURITY.md).

## CI et publication

[CodeQL](../.github/workflows/codeql.yml) analyse séparément les sources Python et les workflows GitHub Actions lors des pull requests vers `main`, après intégration et chaque mercredi. Les résultats sont envoyés à GitHub Code Scanning. Cette analyse statique ne lance ni entraînement ni publication de modèle.

[Dependabot](../.github/dependabot.yml) examine chaque lundi les actions et les fichiers de dépendances Python de la racine. Il regroupe les correctifs et les versions mineures par écosystème et limite à deux les PR de version ouvertes pour chacun. Les propositions restent soumises à une décision humaine. Vérifier les SHA des actions, puis tester séparément les environnements CPU OCR et V13 qui utilisent des versions différentes de `huggingface_hub`. Les installations Python écrites directement dans les commandes des workflows restent à suivre manuellement.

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
