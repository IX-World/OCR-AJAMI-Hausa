# Vérifier les fichiers des releases GitHub

La signature Sigstore couvre le fichier SHA256SUMS d’une version précise. Ses deux premières lignes identifient la release GitHub et le commit de son tag. Chaque ligne suivante donne l’empreinte d’un fichier, notamment celle de l’archive du modèle.

La [notice LICENSE.txt](../release-checksums/LICENSE.txt) a été jointe ultérieurement aux cinq versions GitHub V9 à V13. Elle figure à côté des archives. Les manifestes signés d’origine restent inchangés et ne couvrent que les fichiers qu’ils énumèrent. Pour la notice, comparez le SHA-256 du téléchargement avec celui de la copie versionnée, `a7c3a381a4a26af8bd21713771a295463528eeaee9bac4a65e773a13f9fe6595`.

## Inventaire complémentaire du 16 décembre 2026

Le [manifeste SHA-256](https://github.com/IX-World/OCR-AJAMI-Hausa/blob/8fdad49d8192007d1929d1cb6c80c8a980a4795b/release-checksums/github-assets-20261216.sha256) couvre les 66 pièces jointes GitHub des cinq versions V9 à V13. Les empreintes ont été recalculées sur les téléchargements. Chaque chemin commence par le tag. L’inventaire comprend les cinq notices `LICENSE.txt`, les 37 fichiers d’origine, les manifestes des différents canaux et leurs preuves Sigstore. Les archives de sources produites à la demande par GitHub sont traitées [séparément](#vérification-du-code-source).

GitHub a signé en OpenPGP le [commit de l’inventaire](https://github.com/IX-World/OCR-AJAMI-Hausa/commit/8fdad49d8192007d1929d1cb6c80c8a980a4795b) pour le compte IX-World. Le message signé contient le SHA-256 du manifeste complet. Cette vérification rétrospective complète la signature Sigstore des manifestes d’origine. Elle atteste l’état des téléchargements au 16 décembre 2026.

Pour contrôler l’inventaire, vérifiez la mention **Verified** sur ce commit et l’identité de l’auteur. Dans un dossier vide, utilisez GitHub CLI et GNU Coreutils. L’exemple pour V12 contrôle la signature via l’API GitHub, le condensat inscrit dans le message signé, puis toutes les pièces jointes de cette version.

~~~sh
set -eu
repo=IX-World/OCR-AJAMI-Hausa
rev=8fdad49d8192007d1929d1cb6c80c8a980a4795b
path=release-checksums/github-assets-20261216.sha256
tag=v12-hausa-all-grouped-20261018
gh api "repos/$repo/commits/$rev" \
  --jq 'select(.author.login == "IX-World" and .commit.verification.verified and .commit.verification.reason == "valid") | .commit.verification.payload' > payload
grep -Fx "SHA256 $path = 87bdfe594b80b818f5c3bd6751794483bd492bb39857841a722c8ec0e1d3b25c" payload
gh api "repos/$repo/contents/$path?ref=$rev" -H 'Accept: application/vnd.github.raw+json' > inventory
echo '87bdfe594b80b818f5c3bd6751794483bd492bb39857841a722c8ec0e1d3b25c  inventory' | sha256sum --check --strict
gh release download "$tag" --repo "$repo" --dir "$tag"
grep -F "  $tag/" inventory > selected
sha256sum --check --strict selected
cut -c67- selected | LC_ALL=C sort > expected
find "$tag" -type f | LC_ALL=C sort > actual
diff -u expected actual
~~~

Arrêtez-vous à la première erreur. Une liste différente peut signaler une pièce jointe ajoutée ou supprimée depuis le relevé. Pour contrôler une autre version, changez uniquement la valeur de `tag` et recommencez dans un dossier vide.

## Vérification d’un téléchargement

1. Sur la page de la version, téléchargez SHA256SUMS, SHA256SUMS.sigstore.json et les fichiers souhaités dans un dossier vide. Vérifiez que la première ligne de SHA256SUMS désigne l’adresse exacte de la version voulue.
2. Installez [Cosign 3](https://docs.sigstore.dev/cosign/system_config/installation/) et exécutez cette commande depuis le dossier de téléchargement.

~~~sh
cosign verify-blob \
  --bundle SHA256SUMS.sigstore.json \
  --certificate-identity https://github.com/IX-World/OCR-AJAMI-Hausa/.github/workflows/sign-release-checksums.yml@refs/heads/main \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  SHA256SUMS
~~~

3. Après la réussite de la vérification de signature, contrôlez les empreintes sous Linux ou avec GNU Coreutils. Vérifiez que chaque fichier que vous comptez utiliser figure dans la sortie avec le résultat OK.

~~~sh
sha256sum --check --strict --ignore-missing SHA256SUMS
~~~

La commande permet de télécharger seulement certains fichiers. Pour vérifier tous les fichiers énumérés, téléchargez-les tous et retirez l’option --ignore-missing. En cas d’échec, téléchargez de nouveau les fichiers depuis la page de la version et signalez un écart persistant via le [canal de sécurité du projet](../SECURITY.md).

Le fichier SHA256SUMS.sigstore.json fournit le certificat public éphémère, la signature et la preuve de journalisation. Cosign vérifie ce certificat avec les racines de confiance Sigstore et contrôle l’identité exacte du workflow GitHub Actions et celle de l’émetteur OIDC. [Documentation Sigstore sur la vérification](https://docs.sigstore.dev/cosign/verifying/verify/)

## Vérification du code source

Après vérification de la signature, comparez le commit du tag avec la deuxième ligne de SHA256SUMS. Dans un clone du dépôt, remplacez le tag de cet exemple par celui de votre release.

~~~sh
git fetch origin tag v13-hausa-all-grouped-20261018
git rev-parse 'v13-hausa-all-grouped-20261018^{commit}'
~~~

Si le commit correspond, utilisez ce commit pour accéder au code versionné. Ce contrôle porte sur l’identité Git du code. Les archives « Source code (zip) » et « Source code (tar.gz) » générées par GitHub sont contrôlables via le commit signé.

## Dossier V12 publié sur Zenodo

Téléchargez l’archive depuis le [DOI V12](https://doi.org/10.5281/zenodo.25163095). Le manifeste dédié ZENODO-SHA256SUMS et le certificat avec la signature ZENODO-SHA256SUMS.sigstore.json sont publiés à côté des fichiers de la [version GitHub V12](https://github.com/IX-World/OCR-AJAMI-Hausa/releases/tag/v12-hausa-all-grouped-20261018). La première ligne du manifeste correspond au DOI. Utilisez les mêmes commandes que pour GitHub en remplaçant les noms des deux fichiers par leurs noms préfixés ZENODO-.

## Versions distribuées sur Hugging Face

Les manifestes HUGGINGFACE-SHA256SUMS des versions V9 à V13 et leur signature HUGGINGFACE-SHA256SUMS.sigstore.json sont joints à la release GitHub correspondante. Les fichiers de la révision V10 historique utilisent le préfixe HUGGINGFACE-LEGACY sur la release GitHub V10. La première ligne de chaque manifeste fixe la révision Hugging Face. Téléchargez les fichiers de cette révision et conservez leurs dossiers d’origine, puis appliquez la même vérification Sigstore et SHA-256 avec les deux noms de fichiers du canal Hugging Face.

## Préparation par les mainteneurs

Attribuez un tag unique et inédit à chaque version. Dans la rubrique **Changelog** de la note, décrivez les changements fonctionnels par rapport à la version précédente, les correctifs de sécurité et les avis publics associés. Précisez explicitement si aucun correctif de sécurité n’est annoncé.

Constituez le manifeste dès la préparation de la version, en incluant chaque fichier distribué, y compris les notices. Vérifiez la signature et comparez la liste aux pièces jointes avant publication. Pour tout ajout ultérieur, publiez un inventaire complémentaire signé et daté, liez-le à la note et préservez les fichiers déjà signés.

Vérifiez les fichiers publics et soumettez leur manifeste par une modification du dépôt. Exécutez le [workflow de signature](../.github/workflows/sign-release-checksums.yml) manuellement sur la branche principale main du dépôt canonique en sélectionnant la version. Le workflow télécharge les fichiers énumérés, vérifie leurs empreintes, signe le manifeste au moyen de l’identité OIDC du job et vérifie la signature. Cosign génère une clé de signature éphémère dans le runner et obtient son certificat auprès de Sigstore. La capacité de signer dépend des droits qui permettent de modifier le workflow sur main et de le lancer sur le dépôt canonique.

Après l’exécution, récupérez SHA256SUMS et SHA256SUMS.sigstore.json dans l’artefact de la tâche GitHub Actions et joignez-les à la release GitHub correspondante. Ces deux fichiers doivent rester disponibles à côté des fichiers vérifiables. Pour ajouter une version GitHub, soumettez son manifeste et ajoutez son tag à la liste du workflow. Pour l’archive Zenodo V12, sélectionnez zenodo-v12 et ajoutez le préfixe ZENODO- aux deux fichiers récupérés avant de les joindre à la version GitHub V12. Pour Hugging Face, sélectionnez l’instantané hf correspondant aux révisions fixées dans [l’inventaire](../release-checksums/huggingface-revisions.json). Joignez les deux fichiers avec le préfixe HUGGINGFACE- à la release correspondante. Pour hf-v10-legacy, utilisez HUGGINGFACE-LEGACY- sur la release GitHub V10.

## Relève de publication

Le [mainteneur de secours désigné](../GOVERNANCE.md#relève-github) reprend les issues, les intégrations et les releases depuis son compte GitHub. Après les vérifications CI, il peut publier le paquet OCR dans la release GitHub correspondante, puis lancer le workflow ci-dessus depuis main et y joindre les fichiers de signature. Le script de publication GitHub accepte le mainteneur principal et le mainteneur de secours. La signature utilise l’identité éphémère du workflow. La [procédure d’exercice](https://github.com/IX-World/OCR-AJAMI-Hausa/issues/10) permet de vérifier les opérations avec le compte de secours.

[Permissions GitHub des collaborateurs d’un dépôt personnel](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository)
