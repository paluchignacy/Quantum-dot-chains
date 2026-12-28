# Quantum-dot-chains

Hamiltonian learning z map prądu kropek kwantowych (N = 2, 3, 4): enkoder → θ, dekoder = różniczkowalne
równanie master (`qd_decoder.py`), strata L = (1−α)‖θ̂−θ‖² + α‖I−PD(θ̂)‖². Pytanie: kiedy α>0 wygrywa z α=0
w zależności od złożoności danych i modelu. Szczegóły: `README.md`, wyniki N=2: `results/README.md`.

- Przed decyzją o eksperymencie przeczytaj `agent/playbook.md` (wiedza z dowodami) i `agent/experiments/`.
- System agentowy ACE: `agent/README.md`; skille `next-experiment`, `reflect`, `curate`.
- Klastry ICM (Rysy = GPU, Topola = CPU): skill `icm-clusters`. Hasło wpisuje użytkownik — nie próbuj logować się sam.
- `agent/playbook.md` zmieniaj tylko przez `python agent/tools/playbook.py apply` (delty), nie przepisuj go.
- Wnioski do pracy formułuje człowiek; agent podaje fakty z liczbami i dowodami.
