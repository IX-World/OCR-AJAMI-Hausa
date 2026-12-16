# Politique de sécurité

## Signaler une vulnérabilité

Pour un problème de sécurité lié au code OCR ou à ses scripts, utilisez le [formulaire de signalement privé de GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/security/advisories/new).

Indiquez la version ou le commit concerné, le composant touché et l’impact observé. Partagez seulement les éléments utiles au diagnostic et retirez les données personnelles ou les secrets des pièces jointes.

Le fil privé GitHub permet aux mainteneurs de demander des précisions et de suivre le signalement. Pour un problème de fonctionnement ou de documentation, utilisez le [guide de contribution](CONTRIBUTING.md).

## Avis publics

Les [avis de sécurité du dépôt](https://github.com/IX-World/OCR-AJAMI-Hausa/security/advisories) constituent le registre public du projet. Au 16 décembre 2026, il ne contient aucun avis publié. Ce constat ne garantit pas l’absence de vulnérabilités.

Pour chaque vulnérabilité confirmée, le mainteneur publie un avis après concertation avec la personne qui l’a signalée. Il décrit le composant, les versions touchées, les conditions d’exposition, l’impact, les mesures temporaires et la mise à jour recommandée. Il précise les dates de divulgation et de correction quand elles sont connues. Il met l’avis à jour si une nouvelle version est concernée ou qu’un correctif devient disponible. Les échanges privés et les données personnelles restent confidentiels.

Pour savoir si votre installation est concernée, comparez le tag du paquet ou le résultat de `git rev-parse HEAD` aux versions et révisions citées dans l’avis. Vérifiez aussi si vous utilisez la fonctionnalité concernée dans les conditions indiquées.

## Traitement d’un signalement

1. Un mainteneur accuse réception dans le fil privé et vise un premier retour sous 14 jours calendaires. Il confirme le périmètre et relève les versions concernées, l’impact et les éventuelles mesures temporaires.
2. Le mainteneur évalue le signalement dans un environnement isolé, prépare la correction et vérifie son comportement avec un test ciblé et les vérifications du projet.
3. Le mainteneur coordonne la divulgation avec la personne qui a signalé le problème. L’avis public indique les versions concernées, la version corrigée et la marche à suivre. Il crédite les personnes qui ont signalé la vulnérabilité en respectant toute demande d’anonymat.

Les [attentes de sécurité et le dossier d’assurance](docs/architecture-security.md#sécurité-attendue) décrivent les entrées de confiance, les identifiants de publication et les limites du parcours OCR.
