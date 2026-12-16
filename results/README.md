# Wyniki N=2: supervised vs physics-informed i dopasowanie θ przez dekoder

Stan na 2026-12-16. Wszystkie liczby dotyczą podwójnej kropki (N=2, θ = δ₁, δ₂, t₁₂, U₁₂), map 64×64,
3000 map treningowych (losowe θ) i 500 map OOD (zakres θ 1.5× szerszy). Błąd θ to MSE w jednostkach
zakresu parametru (0–1), jeśli nie podano inaczej.

| plik | zawartość |
|---|---|
| `data/runs.csv` | 30 przebiegów: metryki enkodera (train w trybie eval, test, OOD) i po dopasowaniu |
| `data/refine_trajectory.csv` | błąd θ i mapy w kolejnych krokach dopasowania (analiza niejednoznaczności) |
| `figures/fig1_skalowanie.png` | błąd θ w funkcji liczby danych, przed i po dopasowaniu |
| `figures/fig2_przeuczenie.png` | błąd train vs test i luka uogólniania |
| `figures/fig3_dopasowanie.png` | zbieżność dopasowania i odsetek zbieżnych map OOD |
| `N2/current_gallery.png` | 10 przykładowych map prądu I(V₁, V₂) dla losowych θ (wejście enkodera) |
| `N2/charge_gallery.png` | mapy ładunku ⟨N⟩ dla tych samych θ (tylko poglądowo, nie wchodzą do treningu) |
| `make_figures.py` | wykresy z `data/*.csv` (`python results/make_figures.py`) |

## Najważniejsze wnioski

1. **Sam enkoder: nadzorowany jest lepszy.** Przy pełnych etykietach α=0 odczytuje θ 1.6–2× dokładniej niż α=1
   (physics-informed, jak w Hlearning); α=0.5 wypada jak α=0.
2. **Błąd α=1 to nie niejednoznaczność fizyki, tylko luka amortyzacji.** Dopasowanie θ wprost do mapy przez dekoder
   (start z predykcji sieci) zbiega do prawdziwego θ (błąd ~1e-14): minimum jest jednoznaczne. Sieć α=1 myli się
   w kierunkach, na które mapa jest najmniej czuła (δ w górę, U₁₂ w dół, korelacja błędów −0.8).
3. **Enkoder + dopasowanie fizyką przy ocenie bije oba podejścia osobno.** 100 kroków dopasowania:
   test — błąd praktycznie zero dla każdego enkodera (nawet n=100); OOD — błąd 7–30× mniejszy, 82–91 % map zbiega.
4. **Po dopasowaniu α prawie przestaje mieć znaczenie**: odsetek zbieżnych map różni się o 1–3 pp., w obie strony.
   Na OOD przy n=1000 średni błąd po dopasowaniu jest dla α=0 ~2.5× niższy (6e-4 vs 1.5e-3), bo z niezbieżnych map
   startuje bliżej. Najlepiej i najtaniej: trening nadzorowany (α=0, 34× szybszy, bez dekodera), fizyka tylko przy ocenie.
5. **Dane i model liczą się tylko jako punkt startowy dopasowania.** OOD: 100 → 300 → 1000 map daje 83 → 87 → 90 %
   zbieżnych; mały `cnn_s` tylko 67 % (błąd po dopasowaniu 15× większy niż `cnn_m`). Niezbieżne mapy mają wyłącznie
   θ poza zakresem treningowym.

## Przeprowadzone badania

### 1. Sweep: α × liczba danych × model

`cnn_m` (295 tys. wag): α ∈ {0, 0.5, 1} × n ∈ {100, 300, 1000} × 3 seedy; `cnn_s` (18 tys. wag): α ∈ {0, 0.5, 1}, n=1000,
1 seed. 40 epok, Adam, lr 1e-3 z redukcją ×0.1 w epokach 13 i 26, Rysy (V100).
Trening α=0 trwa ~14 s, α>0 ~460 s (dekoder: równanie master dla 4096 pikseli każdej mapy w każdym kroku).

| `cnn_m`, n | θ test α=0 | α=0.5 | α=1 | θ OOD α=0 | α=1 |
|---|---|---|---|---|---|
| 100 | 2.65e-3 | 2.55e-3 | 5.25e-3 | 3.6e-2 | 4.2e-2 |
| 300 | 5.8e-4 | 6.0e-4 | 9.3e-4 | 2.4e-2 | 2.6e-2 |
| 1000 | 1.7e-4 | 1.8e-4 | 3.0e-4 | 1.7e-2 | 2.2e-2 |

Krzywa uczenia (fig. 1, linie ciągłe): 10× więcej danych daje ~15× mniejszy błąd na teście, na OOD tylko ~2×.
W meV (n=1000, α=0): błąd δ i U₁₂ ~0.002 meV, t₁₂ ~0.0005 meV, czyli kilka razy poniżej k_BT = 0.01 meV.

### 2. Normalizacja strat i przeuczenie

Przegląd historii treningu wykazał, że strata mapy była ~4× mniejsza od straty θ (przy α=0.5 fizyka miała efektywnie
~20 % wagi), a `train_p` liczone w trybie treningowym nie nadawało się do oceny przeuczenia.
Dodano `--loss-norm var` (obie straty dzielone przez wariancję zbioru treningowego; domyślne) i ocenę części zbioru
treningowego w trybie eval. Kontrola (seed 0): α=0 i α=1 bez zmian (Adam nie zależy od stałej skali straty),
α=0.5 z normalizacją jest faktyczną mieszanką (θ test 1.7e-4, mapa 5.4e-5 — najlepsza z trzech).

Przeuczenie (fig. 2): α=0 ma lukę test/train 6× przy n=100 i 2× przy n=1000. α=1 ma lukę ~2×, ale nie dlatego, że
lepiej uogólnia: jego błąd θ już na zbiorze treningowym (2.7e-3 przy n=100) jest gorszy od testowego α=0, mimo że
mapy odtwarza równie dobrze. To był sygnał do badania 3. `cnn_s` ma małą lukę (1.8×), ale za małą pojemność.

### 3. Niejednoznaczność θ → mapa

Na predykcjach testowych (60 map, seed 0):

- **korelacje błędów** α=1: δ₁–δ₂ +0.7, δ–U₁₂ −0.8, t₁₂–δ +0.4…0.7; α=0 ten sam wzór, słabszy (−0.4);
- **czułość mapy** (macierz Fishera JᵀJ, różnice skończone): wartości własne 0.016 / 0.05 / 0.13 / 0.37, wskaźnik
  uwarunkowania ~23 — słabe uwarunkowanie, nie degeneracja; najsłabszy kierunek zmienia się od mapy do mapy;
  osobno najsłabiej widoczne jest t₁₂; błędy α=1 leżą w najsłabszym kierunku w 49 % (α=0: 41 %, losowo: 25 %);
- **dopasowanie θ do mapy** (Adam na θ przez dekoder, lr 1e-3, start z θ̂ sieci): z każdego startu θ zbiega do
  prawdziwego (fig. 3a; α=1, n=1000: 2.3e-4 → 1e-14 w 300 krokach).

Wniosek: θ jest z mapy wyznaczalne jednoznacznie; ograniczeniem jest sieć, która musi obsłużyć wszystkie mapy naraz,
a w słabych kierunkach dostaje ~20× słabszy gradient.

### 4. Dopasowanie przy ocenie dla wszystkich enkoderów

`train.py --eval-only runs/<nazwa> --refine-steps 100` (lr 1e-2) dla 30 zapisanych enkoderów, 300 map testowych
i 500 OOD. Krok lr dobrany na jednym enkoderze: lr 1e-3 → 31 % map OOD zbieżnych, 1e-2 → 88 %, 3e-3 × 200 kroków → 81 %
(Adam przesuwa θ o ~lr na krok, więc odległe starty OOD potrzebują większego kroku).
Mapa zbieżna = błąd θ po dopasowaniu < 1e-4.

| `cnn_m`, n | test po (α=0…1) | OOD przed → po | OOD zbieżne (α=0 / 0.5 / 1) |
|---|---|---|---|
| 100 | ~1e-7 | 3.6–4.2e-2 → 4.8–5.8e-3 | 82 / 83 / 84 % |
| 300 | ~1e-8 | 2.4–2.6e-2 → 1.9–2.4e-3 | 87 / 88 / 87 % |
| 1000 | ~4e-9 | 1.7–2.2e-2 → 0.6–1.5e-3 | 91 / 91 / 89 % |
| `cnn_s`, 1000 | ~1e-8 | 4.8–5.3e-2 → 1.7e-2 | 67 / 67 / 68 % |

Koszt: ~1 s na krok dla 100 map N=2 na V100 (800 map × 100 kroków ≈ 15 min).

## Ograniczenia

- Mapy bez szumu, a dekoder jest identyczny z generatorem: dopasowanie może zejść do zera. Przy szumie pomiarowym
  lub fizyce spoza modelu zatrzyma się na poziomie szumu — tego jeszcze nie sprawdzono.
- Tylko N=2. Dla N=3, 4 dekoder jest dużo droższy (wymiar 64, 256) i powierzchnia straty może mieć więcej złych minimów.
- Harmonogram lr (redukcje w 1/3 i 2/3 epok) nie był zmieniany; physics-informed może potrzebować dłuższego treningu.
- Oś modelu słabo pokryta: `cnn_s` 1 seed, brak większych modeli (ResNet, ViT).
- `cnn_m` α=0, n ∈ {300, 1000}, seed 2: ocena po dopasowaniu doliczona osobno (limit czasu zadania).

## Odtworzenie

```
python train.py --data data/train/N2/dataset.npz --ood-data data/ood/N2/dataset.npz \
    --encoder cnn_m --alpha 0 --n-train 1000 --seed 0 --epochs 40 --head-margin 0.3
python train.py --eval-only runs/N2_cnn_m_a0_n1000_s0 --refine-steps 100 --batch 100 --outdir runs_eval
python results/make_figures.py
```
Siatkę liczono `slurm/sweep_gpu.sbatch` (Rysy). `data/runs.csv` zebrano z `runs/*/metrics.json`, oceny zbioru
treningowego w trybie eval i `runs_eval/*/metrics_eval.json`.
