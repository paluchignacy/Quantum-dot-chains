---
name: reflect
description: ACE Reflector — evaluate a finished or failed experiment (EXP-XXX or Slurm job) against its hypothesis and extract concrete lessons with evidence. Use when jobs finish, when asked "co z tego wynika", "przeanalizuj wyniki", or /reflect EXP-XXX.
---

# Reflector (ACE)

1. Przeczytaj `agent/prompts/reflector.md` — właściwa instrukcja roli.
2. Zbierz wejście dla `EXP-XXX` (argument skilla):
   - `agent/experiments/EXP-XXX.json`
   - na klastrze (skill `icm-clusters`): `sacct -j <job_ids> -X -o JobID%14,State,Elapsed,ExitCode`,
     `python3 agent/tools/results.py runs --filter <prefiks>`, końcówki logów (`tail`, `grep -E "Error|Traceback|epoch=40"`)
   - `python agent/tools/playbook.py show`
3. Zwróć JSON zgodny ze schematem; zapisz jako `agent/reflections/EXP-XXX.json`.
4. W `agent/experiments/EXP-XXX.json` ustaw `status` (completed/failed) i `results` (liczby z tabeli), `reflection: "agent/reflections/EXP-XXX.json"`.
5. Pokaż użytkownikowi `facts`, `verdict` i `thesis_relevant`. Potem uruchom `curate` dla tego eksperymentu.
