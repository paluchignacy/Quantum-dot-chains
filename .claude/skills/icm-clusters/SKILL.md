---
name: icm-clusters
description: Connect to ICM clusters (Topola, Rysy, Okeanos) through user-opened SSH ControlMaster sockets, sync this repo there, submit/inspect Slurm jobs and fetch results. Use whenever a task needs running, checking or collecting jobs on Topola or Rysy (GPU), e.g. "puść N=3 na Rysach", "sprawdź joby", "czy sesje są otwarte".
---

# Klastry ICM: łączenie, joby, wyniki

## Połączenie (hasło wpisuje użytkownik, nie Claude)

Logowanie wymaga hasła/OTP, więc Claude **nie otwiera** połączeń sam. Użytkownik uruchamia w prompcie
Claude Code (prefiks `!`, żeby socket powstał na tej samej maszynie):

```
! ssh -fN -o ControlMaster=yes -o ControlPath=~/.ssh/cm-topola -o ControlPersist=8h ipaluch@hpc.icm.edu.pl
! ssh -fN -o ControlMaster=yes -o ControlPath=~/.ssh/cm-rysy -o ControlPersist=yes -o ServerAliveInterval=60 -o ProxyCommand="ssh -o ControlPath=~/.ssh/cm-topola -W %h:%p ipaluch@hpc.icm.edu.pl" ipaluch@rysy
```

Okeanos: jak Rysy, z `cm-okeanos` i `ipaluch@okeanos`. Rysy i Okeanos idą przez socket Topoli,
więc gdy Topola wygaśnie (8 h), trzeba otworzyć ponownie oba.

Wpisy w `~/.ssh/config` (aliasy używające socketów):

```
Host topola
  HostName hpc.icm.edu.pl
  User ipaluch
  ControlPath ~/.ssh/cm-topola
Host rysy
  HostName rysy
  User ipaluch
  ControlPath ~/.ssh/cm-rysy
  ProxyCommand ssh -o ControlPath=~/.ssh/cm-topola -W %h:%p ipaluch@hpc.icm.edu.pl
```

Sockety **padają przy uśpieniu Maca / zmianie sieci** (w praktyce po ~40 min, nie po 8 h). Przy długim
czekaniu na joby: `caffeinate -i` w osobnym terminalu, `ServerAliveInterval=60` także dla Topoli, a pętle
czekające muszą wykrywać utratę socketu (`ssh -O check rysy || exit`) zamiast milczeć. Joby w Slurmie
liczą się dalej niezależnie od socketu.

Sprawdzenie przed pracą: `ssh -O check topola; ssh -O check rysy`. Brak socketu (`No such file`) →
poproś użytkownika o komendy wyżej; nie próbuj logować się hasłem (`BatchMode=yes` przy testach).

## Pułapki

- **Topola ma csh** jako powłokę logowania: `$(...)`, `2>&1` w poleceniu inline nie działają.
  Zawsze `ssh topola 'bash -s' <<'EOF' ... EOF` (to samo dla Rysów, dla spójności).
- Systemy plików są **osobne**: Topola `/lu/topola/home/ipaluch`, Rysy `/lu/tetyda/home/ipaluch` (`~`).
  Dane wygenerowane na jednym klastrze trzeba przenieść (`rsync`) albo wygenerować na miejscu.
- Slurm nie przechowuje treści skryptów (`sacct -B` → NONE): kod joba czytaj z `WorkDir` (sacct) + `SubmitLine`.
- Rysy: CentOS 7, venv `~/envs/pinns` z torch 2.5.1+cu121 (`slurm/env_rysy.sh`), partycja `gpu` (V100 32 GB).
  Topola: venv bez MKL (`slurm/env.sh`), partycje `el9`/`topola`, CPU.
- Konto Slurm: `-A app-installers` (w plikach `.sbatch`).

## Gdzie jest repo na klastrach

| klaster | katalog | uwagi |
|---|---|---|
| Rysy | `~/pinns` | **kopia przez rsync (nie git)**, wersja w `.commit`; dane `data/`, przebiegi `runs/` |
| Rysy | `~/pinns-lossnorm` | kopia robocza (nie git) z badań N=2: lossnorm, refine, szum |
| Topola | `~/pinns`, `~/pinns-lossnorm` | jw., CPU |

Aktualizacja kodu przed wysłaniem jobów: z lokalnego klonu (zacommitowany stan gałęzi) rsync + `.commit`,
który `train.py` zapisuje w `metrics.json` (provenance):

```
git rev-parse --short HEAD > .commit
rsync -a --exclude data --exclude 'runs*' --exclude logs --exclude results_summary \
      --exclude .git --exclude .claude ./ rysy:pinns/
```

Generator nie potrzebuje GPU: na Rysach `-p gpu` bez `--gres` (same CPU węzła), patrz `slurm/generate_rysy.sbatch`.

## Joby

```
ssh rysy 'bash -s' <<'EOF'
cd ~/pinns && mkdir -p logs
sbatch --export=ALL,N=3 slurm/smoke_gpu.sbatch          # wysłanie
squeue -u ipaluch -o "%.10i %.9P %.25j %.8T %.10M %.10l %R"   # w kolejce / liczy się
sacct -u ipaluch -S $(date +%F) -X -o JobID%15,JobName%25,State,Elapsed,ExitCode,SubmitLine%80
tail -30 logs/<plik>.out
EOF
```

Sesje w tle: `screen -ls` (tmux na Topoli nie ma).

## Wyniki

- Jeden przebieg: `runs/<nazwa>/metrics.json` (`metrics_eval*.json` po `--eval-only`), `history.csv`, `recon.png`.
- Zbiorczo: `python collect.py --runs runs --out results_summary` na klastrze, potem
  `rsync -a rysy:pinns/results_summary/ results_summary/`.
- Małe pliki (csv, png) do `results/N<k>/`; dużych (`*.npz`, `encoder.pt`) nie commitować (`.gitignore`).
