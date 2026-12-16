# Politique de sécurité

## Support des versions

Politique du 16 décembre 2026 pour les logiciels OCR distribués sur GitHub, Hugging Face et Zenodo. Les archives conservent les expériences et leurs résultats. Le mainteneur examine les défauts et fournit les correctifs sur `main` pendant la maintenance active du projet. Ce support prend fin lorsque le dépôt est archivé ou qu’une date de fin de maintenance est annoncée ici. Il n’existe pas de durée minimale garantie.

| Version | Support du logiciel | Fin des mises à jour de sécurité de cette copie |
| --- | --- | --- |
| `main` | Corrections du fonctionnement et de la sécurité, sur la dernière révision | Fin de la maintenance active du projet |
| V9 | Archive de recherche figée | Dès sa publication, sans rétroportage |
| V10, y compris la distribution historique | Archives de recherche figées | Dès la publication de chacune, sans rétroportage |
| V11 | Archive de recherche figée | Dès sa publication, sans rétroportage |
| V12, y compris le dossier Zenodo | Archives de recherche figées | Dès la publication de chacune, sans rétroportage |
| V13 | Archive de recherche figée | Dès sa publication, sans rétroportage |

Un incident sur une ancienne version peut toujours être signalé. Consultez les avis publics et utilisez le code maintenu pour profiter des corrections. Validez la compatibilité des protocoles et des poids avant migration. Pour les questions de reproduction ou un défaut ordinaire, ouvrez une [issue](https://github.com/IX-World/OCR-AJAMI-Hausa/issues). Pour un risque de sécurité, utilisez le canal privé ci-dessous.

## Signaler une vulnérabilité

Pour un problème de sécurité lié au code OCR ou à ses scripts, utilisez le [formulaire de signalement privé de GitHub](https://github.com/IX-World/OCR-AJAMI-Hausa/security/advisories/new).

Indiquez la version ou le commit concerné, le composant touché et l’impact observé. Partagez seulement les éléments utiles au diagnostic et retirez les données personnelles ou les secrets des pièces jointes.

Le fil privé GitHub permet aux mainteneurs de demander des précisions et de suivre le signalement. Pour un problème de fonctionnement ou de documentation, utilisez le [guide de contribution](CONTRIBUTING.md).

## Gestion des secrets et des identifiants

- Utiliser des comptes individuels avec authentification multifacteur. Stocker les identifiants personnels dans un gestionnaire d’identifiants. Exclure les secrets des sources, exemples, journaux, archives, artefacts et discussions de PR. Les jeux de test utilisent des valeurs fictives.
- Pour chaque accès, limiter la portée au service, à la ressource et à la durée nécessaires. En CI, utiliser le jeton éphémère GitHub et OIDC pour la signature. Réserver le secret Actions `HF_TOKEN` à l’étape de publication autorisée sur Hugging Face. Les jobs de test et les PR n’ont pas à le recevoir. Le responsable de publication conserve la maîtrise des comptes externes.
- Le propriétaire vérifie les accès, les portées et les expirations avant chaque publication et à chaque changement de rôle. Renouveler les jetons persistants avant expiration et lors d’un changement de titulaire. Créer le remplacement avec les droits minimaux, mettre à jour le coffre, contrôler le fonctionnement sans afficher la valeur et révoquer l’ancien jeton.
- En cas de fuite présumée, révoquer immédiatement le secret, suspendre les publications concernées et ouvrir un signalement privé. Examiner les journaux et les artefacts exposés, remplacer le secret et vérifier les publications avant reprise. Consigner le service, la date et le responsable de l’opération sans enregistrer le secret.

Les [règles de contrôle des dépendances et du code](docs/security-checks.md) précisent les seuils de blocage, le traitement des alertes et les conditions de publication.

## Avis publics

Les [avis de sécurité du dépôt](https://github.com/IX-World/OCR-AJAMI-Hausa/security/advisories) constituent le registre public du projet. Au 16 décembre 2026, il ne contient aucun avis publié. Ce constat ne garantit pas l’absence de vulnérabilités.

Pour chaque vulnérabilité confirmée, le mainteneur publie un avis après concertation avec la personne qui l’a signalée. Il décrit le composant, les versions touchées, les conditions d’exposition, l’impact, les mesures temporaires et la mise à jour recommandée. Il précise les dates de divulgation et de correction quand elles sont connues. Il met l’avis à jour si une nouvelle version est concernée ou qu’un correctif devient disponible. Les échanges privés et les données personnelles restent confidentiels.

Pour savoir si votre installation est concernée, comparez le tag du paquet ou le résultat de `git rev-parse HEAD` aux versions et révisions citées dans l’avis. Vérifiez aussi si vous utilisez la fonctionnalité concernée dans les conditions indiquées.

## Traitement d’un signalement

1. Un mainteneur accuse réception dans le fil privé et vise un premier retour sous 14 jours calendaires. Il confirme le périmètre et relève les versions concernées, l’impact et les éventuelles mesures temporaires.
2. Le mainteneur évalue le signalement dans un environnement isolé, prépare la correction et vérifie son comportement avec un test ciblé et les vérifications du projet.
3. Le mainteneur coordonne la divulgation avec la personne qui a signalé le problème. L’avis public indique les versions concernées, la version corrigée et la marche à suivre. Il crédite les personnes qui ont signalé la vulnérabilité en respectant toute demande d’anonymat.

Les [attentes de sécurité et le dossier d’assurance](docs/architecture-security.md#sécurité-attendue) décrivent les entrées de confiance, les identifiants de publication et les limites du parcours OCR.
