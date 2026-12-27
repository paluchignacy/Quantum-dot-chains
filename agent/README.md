# System agentowy (ACE) dla Quantum-dot-chains

Agent, który sam proponuje, uruchamia i ocenia eksperymenty (supervised vs physics-informed), ucząc się na
własnych wynikach metodą **ACE — Agentic Context Engineering** (Zhang i in., 2025): zamiast trenować model,
rozwija **playbook** — listę konkretnych wskazówek z dowodami — przez przyrostowe zmiany (delta).

```
 playbook.md ─────► GENERATOR ──► EXP-XXX.json ──► sbatch (Rysy) ──► metrics.json / logi
      ▲             (co dalej?)    hipoteza,                               │
      │                            przewidywanie, koszt                    ▼
  playbook.py apply ◄── CURATOR ◄──────── reflections/EXP-XXX.json ◄── REFLECTOR
  (deterministycznie)   (delty JSON)       (fakty, werdykt, lekcje)    (wynik vs hipoteza)
```

## Niezależność od modelu

Model jest wymiennym silnikiem. Wszystko, co niesie wiedzę i zasady, jest w zwykłych plikach:

| warstwa | pliki | zależy od modelu? |
|---|---|---|
| wiedza | `playbook.md`, `experiments/`, `reflections/`, `playbook_changes.jsonl` | nie |
| role | `prompts/{generator,reflector,curator}.md` — wejście + **ścisły schemat JSON** wyjścia | nie |
| narzędzia | `tools/playbook.py` (delty), `tools/results.py` (podsumowanie) — czysty Python, bez numpy | nie |
| polityka | `config.json` — budżet GPU-h, próg zgody człowieka | nie |
| silnik (teraz) | Claude Code: skille `.claude/skills/{next-experiment,reflect,curate}` + `icm-clusters` | tak |
| silnik (docelowo) | DeepSeek / GLM na klastrze AI przez API zgodne z OpenAI (vLLM / SGLang) | tak |

Model **nigdy** nie przepisuje playbooka — zwraca operacje JSON, a `playbook.py` je stosuje (z odrzucaniem
duplikatów i dziennikiem zmian). To chroni przed „context collapse” niezależnie od jakości modelu.

## Użycie (etap 1: Claude Code)

W repo, w Claude Code:
- `/next-experiment` — propozycja EXP-XXX (powyżej `approval_threshold_gpu_h` czeka na Twoją zgodę)
- `/reflect EXP-XXX` — po zakończeniu jobów: fakty, werdykt vs przewidywanie, lekcje
- `/curate EXP-XXX` — delty do playbooka
- pętla: `/loop 30m sprawdź joby EXP w statusie running; gdy skończone: /reflect, /curate, /next-experiment`

Narzędzia ręcznie:
```
python agent/tools/playbook.py show
python agent/tools/playbook.py apply agent/reflections/EXP-001.ops.json --dry-run
python agent/tools/results.py runs --filter N3_
```

## Etap 2: własny model (DeepSeek / GLM na klastrze AI)

Plan (do zrobienia):
1. `agent/run.py` — pętla bez Claude Code: dla każdej roli składa kontekst (prompt roli + playbook + dziennik +
   wyniki), woła `POST /v1/chat/completions` (endpoint z `config.json`, np. vLLM z GLM), parsuje JSON
   (walidacja schematu, ponowienie przy błędzie), wykonuje akcje przez narzędzia.
2. Narzędzia klastra jako skrypty: `tools/cluster.py submit|status|fetch` (to samo co skill `icm-clusters`).
3. Różne modele dla ról w `config.json` → `models` (np. mocniejszy Generator/Reflector, tańszy Curator).
4. Porównanie silników na tych samych EXP: trafność przewidywań, nieudane joby, GPU-h na wniosek.

Wymagania dla pełnej autonomii: dostęp do klastra bez interakcji (klucz SSH zgodny z regulaminem ICM albo
agent działający na samym klastrze); do tego czasu sockety otwiera człowiek.

## Zasady bezpieczeństwa
- Twardy budżet GPU-h i próg zgody człowieka (`config.json`).
- Każda decyzja ma ślad: wpis EXP, refleksja, delty, commit.
- Agent nie formułuje tez pracy — pole `thesis_relevant` trafia do człowieka do oceny.
