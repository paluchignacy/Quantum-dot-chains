# Playbook: supervised vs physics-informed (Hamiltonian learning kropek kwantowych)

Pamięć agenta w stylu ACE. **Nie edytować ręcznie przez przepisywanie** — zmiany tylko jako delty przez
`python agent/tools/playbook.py apply ops.json` (Curator). Ręczna korekta pojedynczego wpisu jest OK.
`(h:N s:M)` = ile razy wpis pomógł / zaszkodził w decyzji (Reflector → `tag`).

Cel badania: kontrolując złożoność danych (N = 2, 3, 4; n_train) i modelu (enkoder), ustalić, kiedy trening
physics-informed (α>0, dekoder = równanie master) daje lepsze wyniki niż nadzorowany (α=0); oprócz jakości θ
badać generalizację (OOD, przeuczenie) i odporność (szum). Metoda: Hlearning (Pawłowski, Krawczyk, PRB 114, 285415).

## Wnioski fizyczne i identyfikowalność
- [phys-001] (h:1 s:0) θ jest z mapy wyznaczalne jednoznacznie dla N=2 i N=3 — refine przez dekoder zbiega do prawdziwego θ (N=2: ~1e-14 z każdego startu; N=3: 2.3e-15 po 300 krokach ze startu enkodera α=0, 10 map). Ograniczeniem jest sieć/punkt startowy, nie fizyka. — dowód: results/README.md §3, EXP-005
- [phys-002] (h:0 s:0) N=2: błędy α=1 leżą w kierunkach najmniej czułych mapy (δ↑, U₁₂↓, korelacja −0.8); Fisher JᵀJ ma uwarunkowanie ~23 (słabe, nie degeneracja). — dowód: results/README.md §3
- [phys-003] (h:0 s:0) N=3 jest ~11× trudniejsze niż N=2 na teście przy α=0 (n=300: 6.3e-3 vs 5.6e-4; n=1000: 1.7e-3 vs 1.4e-4), na OOD ~1.6–2×. — dowód: EXP-001, runs/N3_cnn_m_a0_n{300,1000}_s0
- [phys-004] (h:0 s:0) N=3: najsłabiej wyznaczane są parametry z udziałem QD3 (t13, t23, U13, U23; α=1 n=300 MAE_norm 0.14–0.17 vs t12 0.056) — QD3 nie ma elektrody, więc wpływa na prąd pośrednio i daje słaby gradient dekodera. — dowód: EXP-001
- [phys-005] (h:1 s:0) N=3 po refine najgorzej wyznaczone są U13 i δ1 (MAE_norm α=0 0.005/0.004), nie tylko parametry QD3 jak w samym enkoderze — słabo uwarunkowany kierunek QD1–QD3. — dowód: EXP-003

## Trening i metryki
- [train-001] (h:0 s:0) N=2: sam enkoder α=0 jest 1.6–2× dokładniejszy niż α=1; α=0.5 (z --loss-norm var) ≈ α=0. — dowód: results/README.md §1
- [train-002] (h:0 s:0) Bez --loss-norm var strata mapy jest ~4× mniejsza i α=0.5 daje fizyce efektywnie ~20 %; zawsze używać var (domyślne). — dowód: results/README.md §2
- [train-003] (h:0 s:0) Przeuczenie oceniać przez train_eval_p / metrics.train (tryb eval), nie train_p (średnia z epoki w trybie train). — dowód: README.md, results/README.md §2
- [train-004] (h:2 s:0) Enkoder + refine przy ocenie bije oba podejścia osobno. N=2: 100 kroków wystarcza, po refine α prawie nie ma znaczenia (OOD 82–91 % zbieżnych). N=3: potrzeba ~300 kroków (lr 1e-2) — wtedy ze startu α=0 test zbiega do ~1e-15, OOD 1.3e-4 (10 map); przy 100 krokach test 9e-5. Najlepsza procedura N=3: α=0 + refine 300 kroków. — dowód: results/README.md §4, EXP-003, EXP-005
- [train-005] (h:0 s:0) Refine: Adam przesuwa θ o ~lr na krok, więc K×lr musi przekraczać błąd enkodera; OOD wymaga lr 1e-2 (1e-3 → tylko 31 % zbieżnych). — dowód: results/README.md §4
- [train-006] (h:0 s:1) N=3, α=0: luka test/train 35× przy n=300 i 6× przy n=1000 (N=2: 6× przy n=100). α>0 zmniejsza lukę (α=1: 1.1×), ale przez wyższy błąd treningowy, nie lepszą generalizację — porównywać błąd testu/OOD, lukę tylko pomocniczo. — dowód: EXP-001
- [train-007] (h:1 s:0) N=3, α>0: błąd θ testu rośnie w pierwszych ~3 epokach (0.09 → 0.15), potem spada; nie przerywać przebiegów z tego powodu. — dowód: EXP-001, logs/sweep_gpu.223606_{2..5}.out
- [train-008] (h:0 s:0) Szum (N=2, eval-only): enkoder rozpada się przy 0.1 (rel 3–4), refine ratuje do ~0.3; do 0.01 szum nieistotny. α nie zmienia odporności istotnie (1 seed). — dowód: ~/pinns-lossnorm/runs_noise na Rysach
- [train-009] (h:0 s:0) N=3: α=1 jest 3.6–4.8× gorsze od α=0 na teście (n=300: 2.3e-2 vs 6.3e-3; n=1000: 8.2e-3 vs 1.7e-3), α=0.5 ≈ α=0 (+8–15 %, 1 seed); wzorzec z N=2 (train-001) utrzymuje się i nasila. — dowód: EXP-001
- [train-010] (h:0 s:1) N=3, α=1: 2× więcej epok (80) poprawia test θ tylko o 25 % (2.28e-2 → 1.71e-2, mapa train 0.072 → 0.043) i α=1 zostaje 2.9× gorsze od α=0 — harmonogram lr NIE jest główną przyczyną. Przy lr=1e-3 trening niestabilny, przy 1e-4 krzywa wypłaszcza się po ~30 epokach. — dowód: EXP-001, EXP-002
- [train-011] (h:0 s:0) α=0 przy 40 epokach jest zbieżne (N=3: 80 epok daje test −6 %, luka 35× → 66×); nie wydłużać treningu nadzorowanego. — dowód: EXP-002
- [train-012] (h:0 s:0) N=3, α=0: pojemność CNN mocno pomaga — test θ n=1000: cnn_s (19k) 9.0e-3, cnn_m (295k) 1.7e-3, cnn_l (4.7M) 9.3e-4 = resnet34 (21M) 9.3e-4; nasycenie ~5M wag. Większy CNN zmniejsza też lukę przy n=300 (cnn_l 11× vs cnn_m 35×). cnn_m nie jest najlepszym punktem odniesienia. — dowód: EXP-004
- [train-013] (h:0 s:0) ViT (vit_t/s/m) przy przepisie CNN (Adam 1e-3, 40 epok, bez warmup) są niedouczone na N=3: train ≈ test, 10–60× gorsze od cnn_l, większy ViT gorszy. To nie jest jeszcze wniosek o architekturze — potrzebny osobny przepis (warmup, mniejszy lr, więcej epok). — dowód: EXP-004
- [train-014] (h:0 s:0) N=3: enkoder α=1 daje gorszy start dla refine niż α=0 — ze startu α=1 refine utyka (100 → 300 kroków: test 4.4e-4 → 2.1e-4, tylko 2×), ze startu α=0 zbiega dokładnie (2.3e-15). Physics-informed w treningu pogarsza też procedurę enkoder + refine (10 map, 1 seed). — dowód: EXP-005, próba 224088

## Koszt i infrastruktura
- [cost-001] (h:0 s:0) Generator map N=3: ~12.5 s/mapę/rdzeń; 3500 map na 16 rdzeniach Rysów ≈ 45 min (slurm/generate_rysy.sbatch). — dowód: job 223598
- [cost-002] (h:2 s:0) Trening N=3, V100: α=0 ~10–15 s/epokę; α>0 ~88 s/epokę (n=300) i ~270 s/epokę (n=1000) → 40 epok ≈ 1.0 h / 3.0 h (potwierdzone; 6 zadań na jednym węźle bez spowolnienia). N=2 α>0: ~460 s cały trening. — dowód: EXP-001, sacct 223606
- [cost-003] (h:1 s:0) Na Rysach zawsze --gres=gpu:volta:1: bez tego job może trafić na TITAN X (12 GB, wolniejszy) i czasy są nieporównywalne. — dowód: job 223599
- [cost-004] (h:1 s:0) Refine N=3 na V100: ~0.29–0.41 s/mapę/krok → 100 kroków × 100 map ≈ 0.8–1.15 h na enkoder; pełne 800 map to ~8 h. Oceniać na 50–100 map (train.py --eval-max, slurm/eval_gpu.sbatch), najpierw próba na 10. — dowód: EXP-003, joby 224088/224112/224113
- [cost-005] (h:0 s:0) Trening α=0 N=3 (40 epok) na V100: 9–90 s na przebieg dla wszystkich enkoderów (cnn_s … resnet34, vit_m); przegląd 14 enkoderów ≈ 0.13 GPU-h. Szacować z czasu epoki, nie z liczby wag. — dowód: EXP-004
- [infra-001] (h:1 s:1) Połączenia z ICM tylko przez sockety otwarte przez użytkownika (hasło); padają co 30–60 min. Pętle czekające muszą wykrywać utratę socketu. Job podsumowujący (`sbatch --dependency=afterany:<joby> -o agent_summary/EXP-XXX.md --wrap 'python3 agent/tools/results.py ...'`) sam zajmuje slot w limicie 2 węzłów i może utknąć w kolejce — jeśli plik nie powstał, czytać wyniki bezpośrednio. — dowód: sesje 2026-12-23..28, joby 224201, 224210
- [infra-002] (h:0 s:0) Topola ma csh: polecenia zawsze przez `ssh host 'bash -s' <<'EOF'`. Rysy ~/pinns to kopia rsync (nie git), wersja w .commit. — dowód: .claude/skills/icm-clusters
- [infra-003] (h:0 s:0) Rysy: limit 2 węzłów na użytkownika (QOSMaxNodePerUserLimit), wspólny z innymi projektami użytkownika (np. hnn-gen); większe tablice i równoległe eksperymenty czekają w kolejce. — dowód: EXP-004, squeue 2026-12-28
- [infra-004] (h:0 s:0) Opcje sbatch zawsze PRZED nazwą skryptu — wszystko po nazwie trafia do skryptu, a job zostaje wysłany. Siatkę sprawdzać przez `python sweep.py ... --list/--count`. — dowód: incydent 224176 (EXP-004)

## Strategia eksperymentów
- [exp-001] (h:2 s:0) Przed dużą siatką: smoke (2 epoki α=0 i α=1) dla nowego N lub enkodera, żeby zmierzyć koszt; dopiero potem sweep. — dowód: EXP-001
- [exp-002] (h:3 s:0) Pozostawać przy ustawieniach N=2 (cnn_m, 40 epok, head-margin 0.3, seed 0) przy nowym N, żeby wyniki były porównywalne; zmieniać jedną oś naraz. — dowód: EXP-001
- [exp-003] (h:1 s:0) Oś modelu dla N=3, α=0 pokryta w EXP-004 (8 enkoderów × n ∈ {300, 1000}, 1 seed). Otwarte: α>0 dla innych enkoderów niż cnn_m (szczególnie cnn_l oraz niedouczone cnn_s i ViT), przepis dla ViT, oś modelu dla N=2. — dowód: results/README.md, EXP-004
