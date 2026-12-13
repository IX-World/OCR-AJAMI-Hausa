# Politique de sécurité

## Signaler une vulnérabilité

Pour un problème de sécurité lié au code OCR ou à ses scripts, utilisez le [formulaire de signalement privé de GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/security/advisories/new).

Indiquez la version ou le commit concerné, le composant touché et l’impact observé. Partagez seulement les éléments utiles au diagnostic et retirez les données personnelles ou les secrets des pièces jointes.

Le fil privé GitHub permet aux mainteneurs de demander des précisions et de suivre le signalement. Pour un problème de fonctionnement ou de documentation, utilisez le [guide de contribution](CONTRIBUTING.md).

## Traitement d’un signalement

1. Un mainteneur accuse réception dans le fil privé et vise un premier retour sous 14 jours calendaires. Il confirme le périmètre et relève les versions concernées, l’impact et les éventuelles mesures temporaires.
2. Le mainteneur évalue le signalement dans un environnement isolé, prépare la correction et vérifie son comportement avec un test ciblé et les vérifications du projet.
3. Le mainteneur coordonne la divulgation avec la personne qui a signalé le problème. L’avis public indique les versions concernées, la version corrigée et la marche à suivre. Il crédite les personnes qui ont signalé la vulnérabilité en respectant toute demande d’anonymat.

Les [attentes de sécurité et le dossier d’assurance](docs/architecture-security.md#sécurité-attendue) décrivent les entrées de confiance, les identifiants de publication et les limites du parcours OCR.
