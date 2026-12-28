---
name: curate
description: ACE Curator — turn a reflection (agent/reflections/EXP-XXX.json) into incremental delta operations on agent/playbook.md and apply them with the deterministic tool. Use after reflect, or /curate EXP-XXX.
---

# Curator (ACE)

1. Przeczytaj `agent/prompts/curator.md` — właściwa instrukcja roli.
2. Wejście: `agent/reflections/EXP-XXX.json` i `python agent/tools/playbook.py show`.
3. Zapisz operacje do `agent/reflections/EXP-XXX.ops.json`.
4. Sprawdź: `python agent/tools/playbook.py apply agent/reflections/EXP-XXX.ops.json --dry-run`; potem bez `--dry-run`
   z `--source EXP-XXX`. **Nie edytuj `agent/playbook.md` bezpośrednio.**
5. Commit: `agent: EXP-XXX reflect + curate (+N add, M update, K tag)`.
