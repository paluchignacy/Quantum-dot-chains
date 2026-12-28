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
- [phys-004] (h:0 s:0) N=3: najsłabiej wyznaczane są parametry z udziałem QD3 (t13, t23, U13, U23; α=1 n=300 MAE_norm 0.14–0.17 vs t12 0.056) — QD3 nie ma elektrody, więc wpływa na prąd pośrednio i daje słaby gradient dekodera. — dowód: EXP-001

## Trening i metryki
- [train-001] (h:0 s:0) N=2: sam enkoder α=0 jest 1.6–2× dokładniejszy niż α=1; α=0.5 (z --loss-norm var) ≈ α=0. — dowód: results/README.md §1
- [train-002] (h:0 s:0) Bez --loss-norm var strata mapy jest ~4× mniejsza i α=0.5 daje fizyce efektywnie ~20 %; zawsze używać var (domyślne). — dowód: results/README.md §2
- [train-003] (h:0 s:0) Przeuczenie oceniać przez train_eval_p / metrics.train (tryb eval), nie train_p (średnia z epoki w trybie train). — dowód: README.md, results/README.md §2
- [train-004] (h:0 s:0) Enkoder + refine przy ocenie bije oba podejścia osobno; po refine α prawie nie ma znaczenia (N=2: OOD 82–91 % map zbieżnych). — dowód: results/README.md §4
- [train-005] (h:0 s:0) Refine: Adam przesuwa θ o ~lr na krok, więc K×lr musi przekraczać błąd enkodera; OOD wymaga lr 1e-2 (1e-3 → tylko 31 % zbieżnych). — dowód: results/README.md §4
- [train-006] (h:0 s:1) N=3, α=0: luka test/train 35× przy n=300 i 6× przy n=1000 (N=2: 6× przy n=100). α>0 zmniejsza lukę (α=1: 1.1×), ale przez wyższy błąd treningowy, nie lepszą generalizację — porównywać błąd testu/OOD, lukę tylko pomocniczo. — dowód: EXP-001
- [train-007] (h:1 s:0) N=3, α>0: błąd θ testu rośnie w pierwszych ~3 epokach (0.09 → 0.15), potem spada; nie przerywać przebiegów z tego powodu. — dowód: EXP-001, logs/sweep_gpu.223606_{2..5}.out
- [train-008] (h:0 s:0) Szum (N=2, eval-only): enkoder rozpada się przy 0.1 (rel 3–4), refine ratuje do ~0.3; do 0.01 szum nieistotny. α nie zmienia odporności istotnie (1 seed). — dowód: ~/pinns-lossnorm/runs_noise na Rysach
- [train-009] (h:0 s:0) N=3: α=1 jest 3.6–4.8× gorsze od α=0 na teście (n=300: 2.3e-2 vs 6.3e-3; n=1000: 8.2e-3 vs 1.7e-3), α=0.5 ≈ α=0 (+8–15 %, 1 seed); wzorzec z N=2 (train-001) utrzymuje się i nasila. — dowód: EXP-001
- [train-010] (h:0 s:0) N=3, α=1 jest niedouczone optymalizacyjnie: mapy treningowe odtwarza 9× gorzej niż α=0 (map_mse_rel 0.071 vs 0.008), strata mapy staje po redukcji lr do 1e-5. Hipoteza: harmonogram lr z N=2 (×0.1 w 1/3 i 2/3 epok) za agresywny dla PI — niezweryfikowana. — dowód: EXP-001, history.csv N3_cnn_m_a1_n300_s0

## Koszt i infrastruktura
- [cost-001] (h:0 s:0) Generator map N=3: ~12.5 s/mapę/rdzeń; 3500 map na 16 rdzeniach Rysów ≈ 45 min (slurm/generate_rysy.sbatch). — dowód: job 223598
- [cost-002] (h:1 s:0) Trening N=3, V100: α=0 ~10–15 s/epokę; α>0 ~88 s/epokę (n=300) i ~270 s/epokę (n=1000) → 40 epok ≈ 1.0 h / 3.0 h (potwierdzone; 6 zadań na jednym węźle bez spowolnienia). N=2 α>0: ~460 s cały trening. — dowód: EXP-001, sacct 223606
- [cost-003] (h:1 s:0) Na Rysach zawsze --gres=gpu:volta:1: bez tego job może trafić na TITAN X (12 GB, wolniejszy) i czasy są nieporównywalne. — dowód: job 223599
- [cost-004] (h:0 s:0) Refine N=3 na pełnych 800 mapach będzie godzinami (N=2: 15 min); oceniać na podzbiorze (~100 map) lub dzielić na joby. — dowód: szacunek z cost-002
- [infra-001] (h:0 s:0) Połączenia z ICM tylko przez sockety otwarte przez użytkownika (hasło); padają przy uśpieniu Maca → przy długim czekaniu `caffeinate -i`; pętle czekające muszą wykrywać utratę socketu. — dowód: sesja 2026-12-23
- [infra-002] (h:0 s:0) Topola ma csh: polecenia zawsze przez `ssh host 'bash -s' <<'EOF'`. Rysy ~/pinns to kopia rsync (nie git), wersja w .commit. — dowód: .claude/skills/icm-clusters

## Strategia eksperymentów
- [exp-001] (h:1 s:0) Przed dużą siatką: smoke (2 epoki α=0 i α=1) dla nowego N lub enkodera, żeby zmierzyć koszt; dopiero potem sweep. — dowód: EXP-001
- [exp-002] (h:1 s:0) Pozostawać przy ustawieniach N=2 (cnn_m, 40 epok, head-margin 0.3, seed 0) przy nowym N, żeby wyniki były porównywalne; zmieniać jedną oś naraz. — dowód: EXP-001
- [exp-003] (h:0 s:0) Oś modelu jest najsłabiej pokryta (tylko cnn_s 1 seed, cnn_m); ResNet/ViT przy α=0 są tanie (minuty) — dobry wypełniacz kolejki obok drogich α>0. — dowód: results/README.md, Ograniczenia
