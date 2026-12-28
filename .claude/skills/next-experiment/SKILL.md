---
name: next-experiment
description: ACE Generator — propose the next research experiment (N, α, n_train, encoder, refine, noise) from the playbook, experiment journal and results, with hypothesis, prediction and GPU cost. Use when asked "co dalej", "zaproponuj eksperyment", or at the start of an agent loop iteration.
---

# Generator (ACE)

1. Przeczytaj `agent/prompts/generator.md` — to jest właściwa instrukcja roli (wspólna dla wszystkich modeli).
2. Zbierz wejście:
   - `python agent/tools/playbook.py show`
   - `agent/experiments/*.json` (status, hipotezy, wyniki)
   - wyniki: lokalnie `python agent/tools/results.py runs` albo na klastrze przez skill `icm-clusters`
     (`ssh rysy 'bash -s'` + `cd ~/pinns && python3 agent/tools/results.py runs`)
   - budżet z `agent/config.json`
3. Wygeneruj JSON zgodny ze schematem z promptu i zapisz jako `agent/experiments/EXP-XXX.json` z `"status": "proposed"`.
4. Jeśli `needs_approval` (koszt > `approval_threshold_gpu_h`) — **pokaż propozycję użytkownikowi i czekaj na zgodę**.
   Inaczej wyślij joby (skill `icm-clusters`), dopisz `job_ids`, `code_commit`, `"status": "running"`.
5. Commit wpisu: `agent: EXP-XXX proposed/started`.
