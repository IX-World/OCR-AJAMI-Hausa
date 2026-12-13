# Contribuer à OCR AJAMI Hausa

Les corrections de documentation, les cas de test et les améliorations du code sont les bienvenus.

## Signaler un problème

[Ouvrez une issue](https://github.com/IX-World/OCR-AJAMI-Hausa/issues/new) avec les informations suivantes.

- Version du projet ou commit, système d’exploitation, versions de Python et de PyTorch.
- Commande exécutée, résultat attendu et résultat observé.
- Exemple minimal, idéalement synthétique, et extrait utile du journal d’exécution.

Utilisez des exemples que vous avez le droit de partager. Retirez les données personnelles et les jetons d’accès des journaux avant de les joindre à une issue.

## Proposer une correction

1. Préparez une branche ou un fork à partir de `main`. Gardez une modification cohérente par pull request.
2. Lancez les [vérifications CPU](README.md#démarrer-en-local) pour les changements de code. Un test synthétique est adapté pour reproduire une régression.
3. Ouvrez une pull request vers `main` et décrivez le problème, la correction et les vérifications effectuées. Si une issue existe, liez-la à votre pull request.

Le [workflow de tests OCR](https://github.com/IX-World/OCR-AJAMI-Hausa/actions/workflows/tests.yml) publie le résultat de la vérification automatique.
