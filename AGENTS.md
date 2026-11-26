# usipro — consignes pour tous les agents

Ce fichier porte les consignes qui valent **pour tous, quel que soit le modèle**
(Claude, Codex, Cursor…). Les règles propres à un outil vivent ailleurs.

## Suivi des chantiers — obligatoire après chaque avancement

Le tableau `suivi` est la vue partagée de l'avancement de **tous les projets de
l'atelier**. Sa donnée vit dans une base, **pas dans le dépôt** : c'est ce qui la
rend lisible et modifiable depuis n'importe quelle session, sans dépendre du
harnais ni du projet où tu travailles.

## À L'OUVERTURE — avant d'écrire la moindre ligne

À chaque **nouvelle session**, et à chaque **demande différente dans une même
session** :

1. **Identifie l'OBJECTIF** — le pourquoi (« Qualité », « Marketing »,
   « Intégrations & déploiement »). `suivi projets` liste ceux du projet.
2. **Identifie la FEATURE** — le sur-quoi (« Export PDF », « Onboarding »).
3. **Découpe** : une TÂCHE qui porte cet objectif et cette feature, puis les
   SOUS-TÂCHES qui la composent.
4. **Alors seulement**, commence à travailler.

    suivi task add "Titre" --objectif "Qualité" --feature "Export PDF"
    suivi sub add <tareaId> "Domaine : sujet" --nota "…"

Une demande qui n'a pas trouvé son objectif et sa feature n'a pas été comprise.
Le découpage n'est pas de l'administratif : c'est la preuve que tu sais où tu
vas.

## LES IDÉES — ce que Denys dépose, ce que tu transformes

Denys ne crée ni tâches ni sous-tâches, et ne touche à aucun statut. Il dépose
des **idées** : une phrase, parfois deux lignes de contexte.

    suivi idees              # ce qui attend d'être découpé
    suivi idee rm <id>       # une fois l'idée devenue des tâches

Regarde-les en début de session. Une idée qui te concerne devient une tâche avec
son objectif et sa feature, puis **retire-la** — sinon elle sera redécoupée
demain par quelqu'un d'autre.

## APRÈS CHAQUE AVANCEMENT

Mets à jour **ta** sous-tâche avec la commande `suivi` (Node pur, aucun SDK
propre à une IA) :

    suivi                                        # le tableau de CE projet (deviné du dossier)
    suivi --tout                                 # tout l'atelier
    suivi move <subId> <estado> --nota "…"       # estado ∈ todo | doing | need | done
    suivi update <subId> --nota "…" --lien "…"
    suivi sub add <tareaId> "Titre" --nota "…" --prioridad P1
    suivi task add "Tâche" --objectif "…" --feature "…" --session "…"
    suivi stale                                  # ce qui dort depuis 7 j ou plus

Le projet est **deviné** depuis le dossier courant — tu n'as pas à le nommer.
`suivi projets` le confirme (▸).

**Les règles :**

- **les statuts sont à toi, pas à Denys.** C'est toi qui fais avancer les cartes
  d'une colonne à l'autre, et qui marques le déploiement. L'interface ne lui
  offre aucun bouton pour le faire : s'il devait le faire, deux mains
  tiendraient le même volant et le tableau finirait par mentir ;

- tu crées la tâche de TA mission et tu ne fais avancer que TES sous-tâches :
  les cartes d'une autre session ne sont pas les tiennes, même quand elles
  dorment ;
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
