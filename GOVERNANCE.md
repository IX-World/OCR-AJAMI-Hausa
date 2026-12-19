# Gouvernance

Le dépôt OCR AJAMI Hausa est maintenu par [Idriss Saadallah, IX-World](https://github.com/IX-World). Le mainteneur traite les issues, valide les changements, décide des versions à publier et suit les signalements privés de sécurité.

## Décisions

Les contributeurs proposent des changements en ouvrant une issue ou une pull request et en suivant le [guide de contribution](CONTRIBUTING.md). Les discussions techniques et les motifs des décisions sont consignés dans ces fils. Le mainteneur tranche les désaccords après échange et s’appuie sur les résultats des vérifications pertinentes avant d’intégrer un changement.

## Responsabilités

| Rôle | Titulaire et responsabilités |
| --- | --- |
| Maintien et publication | IX-World organise les priorités, fusionne les changements et publie les versions et leurs notes. |
| Suivi de la sécurité | IX-World reçoit les signalements par le canal prévu dans la [politique de sécurité](SECURITY.md), suit les corrections et décide avec les personnes concernées de la divulgation. |
| Contribution | Les personnes participant au dépôt peuvent proposer des changements, documenter leurs tests, relire les propositions et signaler les problèmes. |

## Accès aux ressources sensibles

Le propriétaire a confirmé les accès suivants le 16 décembre 2026.

| Compte GitHub | Accès et responsabilités |
| --- | --- |
| [IX-World](https://github.com/IX-World) | Administre le dépôt, ses règles de protection, les droits et les paramètres Actions. Seul responsable des publications du projet sur Hugging Face et Zenodo. |
| [Ahmed227-is](https://github.com/Ahmed227-is) | Accès en écriture au dépôt. Assure la relève GitHub, la revue du code et la publication des versions GitHub en cas d’absence. |
| [bradleymenard60-svg](https://github.com/bradleymenard60-svg) | Accès en écriture au dépôt. Peut proposer, relire et intégrer des changements selon les règles de `main`, lancer des workflows manuels et gérer les versions GitHub. |

Les droits GitHub ne donnent aucun accès personnel aux comptes des deux autres plateformes. La [procédure de signature](docs/release-verification.md#préparation-par-les-mainteneurs) utilise l’identité temporaire du workflow. Mettre à jour cet inventaire à chaque changement de rôle ou de canal.

## Authentification obligatoire

Toute personne habilitée à modifier le dépôt central ou à consulter des données sensibles, notamment les signalements privés, doit utiliser une double authentification cryptographique. Une application TOTP, une clé de sécurité ou une clé d’accès répondent à cette exigence. Un code SMS seul ne suffit pas. Le propriétaire vérifie ce prérequis en privé avant l’attribution et lors des revues d’accès. En cas de perte du second facteur, suspendre l’accès concerné jusqu’à sa remise en conformité.

## Examen avant extension des droits

Avant d’accorder un accès en écriture, un pouvoir d’approbation, une permission de publication ou l’accès à une ressource sensible, le propriétaire doit examiner et approuver la demande. Pour un droit qui le concerne personnellement, il demande une validation indépendante à un autre responsable habilité par APEX.

1. Confirmer l’identité et le compte par un canal connu de l’équipe, vérifier le lien avec le projet et examiner les contributions ou les travaux pertinents.
2. Préciser le besoin, le périmètre, la durée et les droits minimaux. Vérifier la double authentification en privé et expliquer les [règles de gestion des secrets](SECURITY.md#gestion-des-secrets-et-des-identifiants).
3. Consigner dans un registre d’accès réservé à l’équipe le compte, la ressource, la justification, le valideur, la date et la prochaine revue. Suspendre l’attribution tant que l’examen est incomplet. Ne jamais y inscrire de secret ni de code de connexion.
4. Après attribution, vérifier les droits effectifs et actualiser l’inventaire public. Réexaminer les accès avant publication ou en cas de changement de rôle, puis retirer ceux qui ne sont plus nécessaires.

## Revue avant intégration

Chaque changement de `main` passe par une pull request à jour. Les [responsables de la revue](.github/CODEOWNERS) vérifient le diff, les effets attendus, les risques et les tests. La revue porte sur la dernière version de la proposition, y compris pour les contributions automatisées.

1. L’auteur actualise la branche et pousse ses corrections. Le relecteur formule ses demandes dans la PR pour rester indépendant du dernier envoi.
2. Le relecteur vérifie le changement et les résultats des tests CPU, des audits des dépendances et des deux analyses CodeQL. Il demande des corrections si nécessaire. Il choisit **Approve** seulement si la révision examinée lui convient.
3. La fusion nécessite au moins une approbation par une autre personne habilitée et la réussite de tous les contrôles obligatoires, y compris les [audits de dépendances et la protection CodeQL](docs/security-checks.md). Après un changement du diff, vérifier la nouvelle révision et renouveler la revue.

Les contrôles obligatoires s’appliquent aussi aux administrateurs. Examiner les autres résultats visibles dans la PR, dont le fuzzing. Corriger un échec ou consigner dans la PR la justification d’une exception pour un contrôle facultatif avant toute fusion.

Si un mainteneur est indisponible, une autre personne peut proposer le changement depuis un fork. Le mainteneur disponible peut alors relire et intégrer la contribution. Une PR écrite par le seul mainteneur disponible attend un autre relecteur habilité.

## Permissions de la CI

Au 16 décembre 2026, le dépôt accorde par défaut au jeton GitHub Actions un accès en lecture. Les workflows ne peuvent pas créer ou approuver des pull requests avec ce jeton par défaut. Les [workflows](.github/workflows) déclarent les permissions nécessaires aux opérations particulières, par exemple la production d’un jeton OIDC pour la signature. Vérifier ces réglages dans **Settings → Actions → General → Workflow permissions** à chaque modification des droits.

## Relève GitHub

[Ahmed227-is](https://github.com/Ahmed227-is) est le mainteneur de secours désigné par APEX et dispose d’un accès d’écriture au dépôt. En cas d’indisponibilité du mainteneur principal, il peut reprendre le suivi des issues, l’intégration des contributions après validation en CI et la publication des versions du code sur GitHub.

Le contrôle de la continuité de bout en bout doit couvrir l’exercice de ces opérations et la vérification des accès nécessaires aux canaux de publication externes et à la signature.

Le mainteneur de secours reprend le suivi des issues GitHub sous une semaine. Il vérifie la CI avant d’intégrer une modification et prépare les notes de version dans un brouillon GitHub. Les liens de l’exercice et son résultat sont consignés dans une issue.
