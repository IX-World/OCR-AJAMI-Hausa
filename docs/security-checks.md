# Conditions de sécurité avant intégration et publication

Politique du 16 décembre 2026 pour les contributions au logiciel OCR. Elle couvre les bibliothèques Python, les outils de test et de construction, les actions GitHub, le code Python et les workflows. Le mainteneur et le relecteur vérifient les résultats sur la révision à intégrer. La [modélisation des menaces](threat-model.md) décrit les flux, les hypothèses et les limites.

## Dépendances et licences

Sur chaque PR vers `main`, [le workflow d’audit](../.github/workflows/dependency-audit.yml) applique les contrôles suivants.

| Contrôle | Décision |
| --- | --- |
| OSV direct packages and CI tools | Le [script](../.github/scripts/audit_pins.py) envoie à [OSV](https://google.github.io/osv.dev/post-v1-querybatch/) uniquement les noms et versions PyPI des trois manifestes et les versions explicites des commandes `pip install` des workflows. Tout avis, y compris un signalement de paquet malveillant `MAL-`, bloque le contrôle. Une réponse incomplète ou indisponible doit être résolue avant de poursuivre. |
| Audit OSV des dependances Python et Audit OSV de la preparation V13 | Dans deux environnements CPU séparés, relever les versions réellement résolues avec `pip freeze` et les auditer avec `pip-audit` et OSV, dépendances transitives comprises. Tout avis connu bloque l’intégration dès le premier résultat, sans seuil minimal de gravité. |
| Dependency review (licenses and advisories) | [Dependency Review](https://github.com/actions/dependency-review-action) compare le graphe GitHub de la PR avec sa base. Un nouvel avis à partir de la gravité basse, quel que soit le périmètre, ou une licence identifiée hors liste autorisée bloque la PR. La liste SPDX de référence est le champ `allow-licenses` du workflow. |

Les contrôles OSV sont aussi exécutés sur les envois à `main`, sur demande et le lundi. Les alertes Dependabot complètent cette surveillance. Les services n’identifient pas tous les composants, licences ou comportements malveillants. Le relecteur vérifie la provenance et la licence de tout nouvel élément, y compris les outils installés en ligne et les actions épinglées. Refuser les dépendances d’origine douteuse. Pour une licence absente, ambiguë ou incompatible avec la distribution prévue, suspendre l’intégration et la publication jusqu’au retrait du composant ou à la validation documentée des droits. Toute évolution de la liste de licences passe par une PR motivée.

## Analyse statique du code

[CodeQL](../.github/workflows/codeql.yml) analyse Python et GitHub Actions sur chaque PR vers `main`, sur les envois à cette branche et le mercredi. Exiger la réussite des deux analyses et le contrôle de leurs résultats par la protection de branche. Toute nouvelle alerte de sécurité CodeQL, y compris de gravité basse, empêche l’intégration. Corriger la cause et relancer l’analyse. Examiner séparément les remarques de qualité et les recommandations de configuration de Scorecard.

## Traitement et décision de publication

1. Pour toute alerte, le mainteneur identifie la révision, le composant, la version, sa provenance et les utilisateurs exposés. En cas de risque pour des données ou des versions distribuées, suivre la [divulgation coordonnée](../SECURITY.md). Traiter en priorité un composant malveillant ou un risque d’impact élevé. Suspendre immédiatement la diffusion concernée.
2. Corriger, retirer ou remplacer le composant. Ajouter un test de régression si pertinent. Une panne de l’analyse n’autorise pas à ignorer un contrôle. Un constat de non-exposition doit suivre la procédure VEX ci-dessous. Aucun filtre d’exclusion n’est prévu dans les audits.
3. Avant de créer une version, le responsable vérifie sur le commit candidat les résultats CPU, les analyses CodeQL et les audits OSV des deux environnements. Il vérifie également les revues de dépendances des PR intégrées, les alertes ouvertes et les droits des éléments redistribués. Si nécessaire, relancer les audits sur `main` et vérifier que le SHA correspond au candidat. Consigner les liens vers les résultats et la décision dans le dossier de publication.
4. Reporter la publication tant qu’un contrôle manque, qu’une violation de licence subsiste ou qu’une alerte applicable reste ouverte. Après correction, reprendre la revue sur la nouvelle révision avant de [signer et vérifier les fichiers](release-verification.md). La décision de publier appartient au mainteneur. Les protections de branche ne constituent pas une autorisation automatique de publication.

## Analyse dynamique et revue humaine

Avant chaque version majeure, exécuter [Atheris](../.github/workflows/fuzzing.yml) sur la révision candidate. La CI varie les entrées de la normalisation OCR et du décodeur CTC et confronte leurs résultats à des calculs de référence. Vérifier le commit, la graine, le nombre d’essais et le résultat. En cas d’écart, suspendre la diffusion, réduire l’entrée à un cas synthétique et ajouter un test de régression. Le responsable conserve le lien du run réussi dans le dossier de version.

Pour la revue de sécurité, un membre de l’équipe ou un tiers examine les exigences et le [modèle de menaces](threat-model.md). Le compte rendu indique la date, le périmètre, la révision, le relecteur, les décisions et les risques restants. Examiner notamment les fichiers reçus du corpus, le chargement des poids et la séparation entre les postes d’entraînement et les tâches de publication. Les informations sensibles restent dans le canal privé.

## Registre VEX

Au 16 décembre 2026, l’équipe n’a écarté aucune vulnérabilité d’un composant au motif qu’elle n’affectait pas l’OCR. Aucun document de non-exposition n’est donc référencé à cette date.

Pour chaque future décision de ce type, joindre un document [OpenVEX](https://github.com/openvex/spec) à l’avis ou au rapport de la version et ajouter son lien ici. Indiquer l’auteur, la date et la révision du document, l’identifiant de la vulnérabilité, le composant et sa version, le logiciel et les versions évaluées, le statut `not_affected`, la justification technique et les éléments qui permettent de la vérifier. Faire relire cette conclusion indépendamment avant de la publier. La réévaluer quand le composant, la configuration ou le chemin d’exécution change. Un document VEX ne désactive aucun contrôle de CI.

## Périmètre des versions de recherche

Les [cinq versions GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/releases) proviennent du même dépôt de développement. Les instantanés Hugging Face et le dossier logiciel Zenodo sont des copies de distribution. Aucun autre dépôt de sous-projet logiciel n’est intégré à la construction.

La revue d’inventaire du 16 décembre a porté sur les [66 pièces jointes](../release-checksums/github-assets-20261216.sha256), dont six ZIP contenant 340 entrées de fichiers, les [six révisions Hugging Face](../release-checksums/huggingface-revisions.json) et le [dossier Zenodo V12](../release-checksums/zenodo-v12/SHA256SUMS). Ces distributions associent sources Python, données sérialisées, résultats et documentation. Les fichiers PyTorch contiennent les paramètres ou les cibles du modèle. Les utilisateurs installent les bibliothèques natives séparément. Aucun exécutable ou bibliothèque compilée n’est livré dans ces versions.

Réexaminer ce périmètre à chaque version. Si un logiciel compilé est distribué, produire à la construction une nomenclature logicielle (SBOM) versionnée et la joindre à la version. Si un nouveau sous-projet est intégré, vérifier avant publication que sa protection atteint au moins celle de ce dépôt.
