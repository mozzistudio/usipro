# usipro — consignes pour tous les agents

Ce fichier porte les consignes qui valent **pour tous, quel que soit le modèle**
(Claude, Codex, Cursor…). Les règles propres à un outil vivent ailleurs.

## Suivi des chantiers — obligatoire après chaque avancement

Le tableau `suivi` est la vue partagée de l'avancement de **tous les projets de
l'atelier**. Sa donnée vit dans une base, **pas dans le dépôt** : c'est ce qui la
rend lisible et modifiable depuis n'importe quelle session, sans dépendre du
harnais ni du projet où tu travailles.

Après chaque avancement, mets à jour **ta** sous-tâche avec la commande `suivi`
(Node pur, aucun SDK propre à une IA) :

    suivi                                        # le tableau de CE projet (deviné du dossier)
    suivi --tout                                 # tout l'atelier
    suivi move <subId> <estado> --nota "…"       # estado ∈ todo | doing | need | done
    suivi update <subId> --nota "…" --lien "…"
    suivi sub add <tareaId> "Titre" --nota "…" --prioridad P1
    suivi task add "Tâche" --objectif "…" --session "…"
    suivi stale                                  # ce qui dort depuis 7 j ou plus

Le projet est **deviné** depuis le dossier courant — tu n'as pas à le nommer.
`suivi projets` le confirme (▸).

**Les règles :**

- tu ne touches QUE ta sous-tâche ; les tâches (les groupements) appartiennent à
  Denys ;
- le titre d'une sous-tâche est **SYNTHÉTIQUE** — format `Domaine : sujet`,
  40 caractères au plus (ex. « GA4 : identifiant »), jamais une phrase
  descriptive. Le serveur refuse au-delà ;
- **chaque sous-tâche DOIT porter une note INSTRUCTIVE (`--nota`) — quoi,
  comment, pourquoi, critère de fin. Jamais une répétition du titre.** C'est ce
  que la carte affiche pour qu'un lecteur, ou une autre IA, comprenne sans
  contexte. Le serveur refuse sans note ;
- une tâche exige un **projet** et un **objectif** : sans objectif ce n'est pas
  une mission, c'est une note ;
- un lien (`--lien`) quand il existe (PR, commit) ;
- une sous-tâche bloquée passe en `need` avec la raison en note ; `stale` la
  relance.
