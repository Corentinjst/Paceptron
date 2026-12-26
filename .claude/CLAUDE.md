# Paceptron

- Avant de planifier ou de coder : lire « Guidelines for Claude Code » et le milestone en cours dans `SPEC.md`.
- Avant de commiter : `scripts/check.sh` (exactement les vérifications de la CI).

# Conventions Git

## Messages de commit

- Format Conventional Commits, sur une seule ligne, en anglais : `<type>: <message>`
  - Types : `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`
  - Exemple : `feat: add pacing strategy`
- Pas de corps (description) : uniquement la ligne de titre.
- Aucune mention de co-auteur : jamais de ligne `Co-Authored-By`, ni d'autre attribution (y compris à Claude).
