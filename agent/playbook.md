# Playbook: supervised vs physics-informed (Hamiltonian learning kropek kwantowych)

Pamięć agenta w stylu ACE. **Nie edytować ręcznie przez przepisywanie** — zmiany tylko jako delty przez
`python agent/tools/playbook.py apply ops.json` (Curator). Ręczna korekta pojedynczego wpisu jest OK.
`(h:N s:M)` = ile razy wpis pomógł / zaszkodził w decyzji (Reflector → `tag`).

Cel badania: kontrolując złożoność danych (N = 2, 3, 4; n_train) i modelu (enkoder), ustalić, kiedy trening
physics-informed (α>0, dekoder = równanie master) daje lepsze wyniki niż nadzorowany (α=0); oprócz jakości θ
badać generalizację (OOD, przeuczenie) i odporność (szum). Metoda: Hlearning (Pawłowski, Krawczyk, PRB 114, 285415).

## Wnioski fizyczne i identyfikowalność
- [phys-001] (h:0 s:0) N=2: θ jest z mapy wyznaczalne jednoznacznie — refine przez dekoder zbiega do prawdziwego θ (~1e-14) z każdego startu; ograniczeniem jest sieć, nie fizyka. — dowód: results/README.md §3
- [phys-002] (h:0 s:0) N=2: błędy α=1 leżą w kierunkach najmniej czułych mapy (δ↑, U₁₂↓, korelacja −0.8); Fisher JᵀJ ma uwarunkowanie ~23 (słabe, nie degeneracja). — dowód: results/README.md §3
- [phys-003] (h:0 s:0) N=3 jest ~11× trudniejsze niż N=2 na teście przy α=0 (n=300: 6.3e-3 vs 5.6e-4; n=1000: 1.7e-3 vs 1.4e-4), na OOD ~1.6–2×. — dowód: EXP-001, runs/N3_cnn_m_a0_n{300,1000}_s0

## Trening i metryki
- [train-001] (h:0 s:0) N=2: sam enkoder α=0 jest 1.6–2× dokładniejszy niż α=1; α=0.5 (z --loss-norm var) ≈ α=0. — dowód: results/README.md §1
- [train-002] (h:0 s:0) Bez --loss-norm var strata mapy jest ~4× mniejsza i α=0.5 daje fizyce efektywnie ~20 %; zawsze używać var (domyślne). — dowód: results/README.md §2
- [train-003] (h:0 s:0) Przeuczenie oceniać przez train_eval_p / metrics.train (tryb eval), nie train_p (średnia z epoki w trybie train). — dowód: README.md, results/README.md §2
- [train-004] (h:0 s:0) Enkoder + refine przy ocenie bije oba podejścia osobno; po refine α prawie nie ma znaczenia (N=2: OOD 82–91 % map zbieżnych). — dowód: results/README.md §4
- [train-005] (h:0 s:0) Refine: Adam przesuwa θ o ~lr na krok, więc K×lr musi przekraczać błąd enkodera; OOD wymaga lr 1e-2 (1e-3 → tylko 31 % zbieżnych). — dowód: results/README.md §4
- [train-006] (h:0 s:0) N=3, α=0: luka test/train 35× przy n=300 i 6× przy n=1000 (N=2: 6× już przy n=100) — reżim, gdzie fizyka w treningu ma szansę pomóc. — dowód: EXP-001
- [train-007] (h:0 s:0) N=3, α>0: błąd θ testu rośnie w pierwszych ~3 epokach (0.09 → 0.15), potem spada; nie przerywać przebiegów z tego powodu. — dowód: EXP-001, logs/sweep_gpu.223606_{2..5}.out
- [train-008] (h:0 s:0) Szum (N=2, eval-only): enkoder rozpada się przy 0.1 (rel 3–4), refine ratuje do ~0.3; do 0.01 szum nieistotny. α nie zmienia odporności istotnie (1 seed). — dowód: ~/pinns-lossnorm/runs_noise na Rysach

## Koszt i infrastruktura
- [cost-001] (h:0 s:0) Generator map N=3: ~12.5 s/mapę/rdzeń; 3500 map na 16 rdzeniach Rysów ≈ 45 min (slurm/generate_rysy.sbatch). — dowód: job 223598
- [cost-002] (h:0 s:0) Trening N=3, V100: α=0 ~10–15 s/epokę; α>0 ~88 s/epokę (n=300) i ~280 s/epokę (n=1000) → 40 epok ≈ 1 h / 3+ h. N=2 α>0: ~460 s cały trening. — dowód: EXP-001
- [cost-003] (h:0 s:0) Na Rysach zawsze --gres=gpu:volta:1: bez tego job może trafić na TITAN X (12 GB, wolniejszy) i czasy są nieporównywalne. — dowód: job 223599
- [cost-004] (h:0 s:0) Refine N=3 na pełnych 800 mapach będzie godzinami (N=2: 15 min); oceniać na podzbiorze (~100 map) lub dzielić na joby. — dowód: szacunek z cost-002
- [infra-001] (h:0 s:0) Połączenia z ICM tylko przez sockety otwarte przez użytkownika (hasło); padają przy uśpieniu Maca → przy długim czekaniu `caffeinate -i`; pętle czekające muszą wykrywać utratę socketu. — dowód: sesja 2026-12-23
- [infra-002] (h:0 s:0) Topola ma csh: polecenia zawsze przez `ssh host 'bash -s' <<'EOF'`. Rysy ~/pinns to kopia rsync (nie git), wersja w .commit. — dowód: .claude/skills/icm-clusters

## Strategia eksperymentów
- [exp-001] (h:0 s:0) Przed dużą siatką: smoke (2 epoki α=0 i α=1) dla nowego N lub enkodera, żeby zmierzyć koszt; dopiero potem sweep. — dowód: EXP-001
- [exp-002] (h:0 s:0) Pozostawać przy ustawieniach N=2 (cnn_m, 40 epok, head-margin 0.3, seed 0) przy nowym N, żeby wyniki były porównywalne; zmieniać jedną oś naraz. — dowód: EXP-001
- [exp-003] (h:0 s:0) Oś modelu jest najsłabiej pokryta (tylko cnn_s 1 seed, cnn_m); ResNet/ViT przy α=0 są tanie (minuty) — dobry wypełniacz kolejki obok drogich α>0. — dowód: results/README.md, Ograniczenia
