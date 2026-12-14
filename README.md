# Personalized Chess Engine

Per-player fine-tuning of the [ALLIE](https://github.com/ippolito-cmu/allie) chess language
model, plus an independent board-representation retrieval layer. Research code for a
TÜBİTAK 2209/A project: modelling *individual* players — not average skill levels — from
their own Lichess games. You can see the detailed results from ResultReport.pdf

> ALLIE is a third-party dependency and is **not** distributed here. Clone it from upstream
> (MIT, © 2024 Yiming Zhang); see [Attribution](#attribution).

## Pipeline

| Stage | Command | Output |
|---|---|---|
| 0. Data | `preprocessing/` | `data/<PLAYER>.jsonl` |
| 1. LoRA | `python -m src.finetune` | `models/lora/<PLAYER>/` |
| 2. Eval (optional) | `python -m src.evaluate` | phase × top-1/3/5 |
| 3. Board encoder | `src.irl_board` (library) | IRL `R(s,a)` |
| 4. Retrieval | `python -m src.knn_router` | `P = λ·P_kNN + (1−λ)·P_ALLIE` |
| 5. Stats (optional) | `python -m src.paired_stats` | paired table |

`python -m src.pipeline` runs the whole chain (PGN conversion/split → fine-tune →
retrieval → report) end to end and writes all statistics.
The reported configuration is summarized under
[Configuration behind these numbers](#configuration-behind-these-numbers); preprocessing
details: [Data preprocessing](#data-preprocessing).

## Results

Final results from the TÜBİTAK 2209/A report; figures below are extracted
from that report. Population: **406 Lichess blitz players**, ~20,000 ± 100 games each
(June 2013 – October 2024; 3–8 min controls, rating variance < 100, ≥ 20,000 games).
Metric: top-1 move-matching accuracy on the target player's own moves (eval masking;
the first five moves are skipped).

| Model | Mean top-1 | vs. base ALLIE | vs. MAIA Individual |
|---|---:|---:|---:|
| Base ALLIE (not personalized) | 56.07% | — | +5.03 pp |
| MAIA Individual (reproduced) | 51.04% | −5.03 pp | — |
| **Personalized ALLIE (LoRA)** | **60.37%** | **+4.30 pp** | **+9.33 pp** |

- LoRA fine-tuning improves **every player** (406/406 positive) and beats MAIA Individual
  by **+9.33 pp** (18.28% relative), paired *t* = 132.9, Cohen *d* = 6.60, 95% CI
  [+9.19, +9.46].
- The gain is concentrated in the early game: **+11.8 pp** in the post-opening phase
  (plies 10–20), **+3.2 pp** in the middlegame, and **+1.2 pp** in the endgame
  (vs. MAIA Individual).
- The independent IRL board representation + kNN/CBR ensemble adds **+2.60 pp** over the
  fine-tuned model with adaptive λ (+2.36 pp with fixed λ) and is positive for **394/406**
  players.
- IRL-only and IRL+DQN retrieval are statistically indistinguishable (+2.42 vs. +2.38 pp;
  paired *t* = −1.08, n = 20), so the simpler IRL-only representation is used.
- Player-loss-only training adds **+0.49 pp** top-1 over full-game loss (12/12 players,
  *p* < 0.001).
- Training the 406 adapters took **123.3 h** in total (median **18.7 min/player**); the
  median best checkpoint was iteration **7,500**.

### Figures

![Elo distribution of the 406 players](figures/fig1_elo_distribution.png)

**Figure 1.** Mean blitz Elo of the 406 players (range 1338–2383, median 1766).

![White/black balance in the dataset](figures/fig2_color_balance.png)

**Figure 2.** White/black balance in the dataset (≈50/50; median white share ≈49.9%).

![Fine-tuning curves and per-player training statistics](figures/fig3_training_curves.png)

**Figure 3.** Fine-tuning behaviour: median validation top-1, per-player improvement,
best-checkpoint iteration, and per-player training time. Total training time 123.3 h,
median 18.7 min/player.

![Mean top-1 comparison](figures/fig4_top1_comparison.png)

**Figure 4.** Mean top-1 move-matching accuracy with 95% confidence intervals (n = 406).
The fine-tuned model uses bf16 LoRA without quantization.

![Personalization gain by game phase](figures/fig5_phase_gains.png)

**Figure 5.** Personalization gain by game phase (opening/post-opening, middlegame,
endgame); the gain is concentrated in the early phase.

![kNN-CBR ensemble gain distribution](figures/fig6_cbr_ensemble_gain.png)

**Figure 6.** Distribution of the kNN-CBR ensemble gain over the fine-tuned model
(n = 406; positive for 394 players).

### Configuration behind these numbers

- Base model: ALLIE `medium` (GPT-2-medium architecture, ~300M parameters).
- LoRA: rank 16, α = 32, dropout 0.05 on `c_attn` / `c_proj` / `c_fc`; bf16 without
  quantization.
- Optimization: 3 epochs, batch 4, learning rate 2×10⁻⁴ → 2×10⁻⁵ (cosine), 100-step
  warmup; validation every 500 steps, early stopping with patience 3.
- Split: 80/5/15 per player (seed 42); evaluation on the held-out test split, on the
  target player's moves only.
- Board encoder: 37×8×8 input, ResNet with 6 residual blocks and 128 channels,
  population-pretrained on the pooled data of all 406 players; its 2048-dimensional IRL
  embedding is the kNN retrieval space.

## Layout

```
preprocessing/      user PGN -> data/<PLAYER>.jsonl + canonical 80/5/15 split
src/                project code: core, finetune, evaluate, pipeline, knn_router,
                    irl_board, pretrain_board, paired_stats, summary, paths, train_log
src/allie/          ALLIE checkout (git-ignored; clone from upstream, not distributed)
data/               your PGN/JSONL files (git-ignored)
models/             base checkpoint, per-player LoRA, optional board encoder (git-ignored)
results/            pipeline outputs (git-ignored)
figures/            report figures used in Results
```

## Setup

Python 3.11 (`conda` or `venv`), run every command from the repository root.

```bash
conda create -n allie python=3.11 -y && conda activate allie
python -m pip install --upgrade pip setuptools wheel
```

Install CUDA torch **before** the rest (PyPI may resolve to a CPU-only build):

```bash
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"  # ... True
pip install -r requirements.txt
```

Clone ALLIE into `src/allie` (this is the only vendored third-party code):

```bash
git clone https://github.com/ippolito-cmu/allie src/allie
```

Download the base ALLIE checkpoint (~3.5 GB) directly to
`models/medium/best.pt`:

```bash
pip install huggingface_hub
hf download yimingzhang/allie-models medium/best.pt \
  --repo-type dataset --local-dir models
# -> models/medium/best.pt
```

> Use only the `medium/best.pt` file. Downloading the whole
> `yimingzhang/allie-models` dataset also pulls every ablation checkpoint (~41 GB).

### Datasets and trained models

The study data and trained models are published on Hugging Face:

- [`etaishi/lichessgames`](https://huggingface.co/datasets/etaishi/lichessgames):
  raw monthly Lichess blitz PGN archives, the extracted/preprocessed per-player
  JSONL splits (`fine_tune_data_all/`), and the per-player fine-tuned checkpoints
  under `models/`.
- [`etaishi/personalized-chess-pretrained`](https://huggingface.co/datasets/etaishi/personalized-chess-pretrained):
  the population-pretrained board encoder (`board_resnet.pt`).

Put your own PGN file(s) under `data/`. The pipeline converts and splits them for you:

```bash
python -m src.pipeline
# data/<PLAYER>.pgn -> data/<PLAYER>.jsonl -> data/<PLAYER>_{train,val,test}.jsonl
# -> fine-tune -> retrieval -> results/pipeline/
```

To inspect the intermediate files first, run the two preprocessing steps manually:

```bash
python preprocessing/pgn_to_jsonl.py
# data/<PLAYER>.pgn -> data/<PLAYER>.jsonl

python preprocessing/split_player.py --player "<PLAYER>" --data-dir data --out-dir data
# -> data/<PLAYER>_{train,val,test}.jsonl
```

Pass `--skip_pgn` to `src.pipeline` when the JSONL files already exist and you do not want
the automatic PGN conversion step.

### Compute requirements

- **Disk:** ~3.5 GB for the base checkpoint before the first run. Each fine-tuned player
  adds ~24 MB (`best` + `last`) and ~72 MB (`resume`), so budget a few GB for a cohort.
- **Fine-tuning:** one CUDA GPU with **8 GB+ VRAM** is the reported setup. CPU works but is
  far too slow for a full run.
- **Retrieval:** the reported parallel stage used a **48 GB GPU + 32 CPU cores**, running
  4-6 players concurrently. Retrieval is the heaviest stage.
- **Measured reference:** on an RTX 4060 Laptop (8 GB), three local players with a
  ~12k-iteration budget took **226-442 s per player** (early stopping included); a
  2-iteration smoke run took ~50 s including model loading. Runtime scales with
  `--store_games` / `--test_games`.

## Data preprocessing

This repository does **not** download game data automatically. You supply the PGN
file(s) yourself under `data/` (or fetch them from
[`etaishi/lichessgames`](https://huggingface.co/datasets/etaishi/lichessgames));
`preprocessing/` only converts them to the per-player format the rest of the
repository trains on.

### Pipeline

```
 user PGN (data/<PLAYER>.pgn)
              │
 [1] pgn_to_jsonl.py      PGN -> data/<PLAYER>.jsonl  (ALLIE format + player-color)
              │
 [2] split_player.py      <PLAYER>.jsonl -> <PLAYER>_{train,val,test}.jsonl  (80/5/15, seed 42)
```

`pgn_to_jsonl.py` reads every `data/*.pgn`. The player name comes from the file
name (`<PLAYER>.pgn`); if that name is not in the games, the converter picks the
most frequent `White`/`Black` header. Use `--player <PLAYER>` for a single PGN with
an arbitrary file name, or `--input_dir` / `--output_dir` to point elsewhere. A
file with fewer than `--min_games` (default 100) usable games is skipped.

### Scripts

| File | Role |
|---|---|
| `preprocessing/pgn_to_jsonl.py` | PGN → ALLIE JSONL (adds `player-color`). |
| `preprocessing/split_player.py` | **The** canonical 80/5/15 split (seed 42) — the only implementation. |

### Notes

- **Player selection is yours.** Provide the PGN(s) of the player(s) you want to
  model; the repository keeps no downloader or dump-extraction stage.
- **Blitz band.** The JSONL converter keeps games with a base time of 180–480 s
  (3–8 min, `VALID_TIME_CONTROLS`). Other controls are skipped.
- **No endgame cut.** The converter uses the PGN as-is and does not truncate the
  endgame time scramble. If you need that 3-8 minute blitz protocol, pre-cut the
  games yourself before conversion.
- **`moves-seconds` is zeros.** The converter emits `[0] * len(moves)`; the `%clk`
  values are not carried into the JSONL, so ALLIE's time head has no signal on
  this data.
- **One split implementation.** The 80/5/15 (seed 42) split lives in
  `preprocessing/split_player.py` and nowhere else. The raw JSONL line order is
  part of the contract — the shuffle acts on it, so do **not** re-sort the input,
  or every previously reported test set changes.
- **Requirements.** `python-chess`, `tqdm` (installed by `requirements.txt`).

## Board encoder (optional)

`models/board_pretrain/board_resnet.pt` (~23 MB) is a population-pretrained encoder.
It is **optional**: when the file is absent, `--board_init auto` starts from a random
encoder and IRL personalizes it from scratch.

Download the pretrained encoder from Hugging Face:

```bash
hf download etaishi/personalized-chess-pretrained board_resnet.pt \
  --repo-type dataset --local-dir models/board_pretrain
# -> models/board_pretrain/board_resnet.pt
```

You can also train your own encoder from the pooled `<PLAYER>_train` splits:

```bash
python -m src.pretrain_board --n_players 0 --games_per 2000 --epochs 8
# --n_players 0 (default) = every <PLAYER>_train.jsonl in data/
# -> models/board_pretrain/board_resnet.pt
```

The reported board was pretrained on **all 406 players** of the study population
(architecture: 37×8×8 planes / 6 residual blocks / 128 channels). The checkpoint does not
record the pretraining subset or epoch count; the documented recipe is:

```bash
python -m src.pretrain_board --n_players 406 --games_per 2000 --epochs 8
```

Contribution: the board policy alone is not ensembled (fitted weight → 0); retrieval keyed
by the board representation adds **+2.60 pp mean** over 406 players (394/406 positive).

## Usage

Run from the repository root.

### One command (recommended)

Put your data under `data/` as `<PLAYER>.pgn`, `<PLAYER>.jsonl`, or the three split files,
then:

```bash
python -m src.pipeline
# or select players explicitly:
python -m src.pipeline --players "<PLAYER1>" "<PLAYER2>"
```

With no `--players`, the pipeline discovers every player under `data/`; it converts
`*.pgn` to JSONL (unless `--skip_pgn`), creates missing 80/5/15 splits, then fine-tunes and
runs retrieval.

Writes `results/pipeline/`: `report.md`, `summary.csv`, `phase_metrics.csv`,
`paired_stats.json`, `knn_irl.csv`, `stats/`, `eval/`, `logs/`. No separate `evaluate`,
CSV merge or `paired_stats` run is needed. Completed fine-tunes and existing retrieval
stats are skipped. Flags: `--skip_pgn`, `--skip_finetune`, `--skip_retrieval`, `--force`,
`--board_init`, `--pretrain_board`, `--store_games`, `--extract_chunk`.

### Manual fine-tune (one player)

```bash
python -m src.finetune --player "<PLAYER>" \
  --train_file "data/<PLAYER>_train.jsonl" \
  --val_file   "data/<PLAYER>_val.jsonl" \
  --output_dir models/lora \
  --epochs 3 --early_stop_patience 3
```

The run prints the final test evaluation (overall + per-phase top-1/3/5) and records it as
`final_test_eval` in `<PLAYER>_lora_stats.jsonl`. It resumes from
`models/lora/<PLAYER>/<PLAYER>_lora_resume.pt`.

### Optional stages

```bash
# re-evaluate an existing checkpoint without retraining
python -m src.evaluate --players "<PLAYER1>" "<PLAYER2>"

# IRL + kNN/CBR retrieval
python -m src.knn_router --player "<PLAYER>" --board_init auto \
  --csv "results/retrieval_irl/csv/<PLAYER>.csv" --stats_dir results/retrieval_irl/stats

# paired statistics on an existing CSV
python -m src.paired_stats results/retrieval_irl/knn_irl.csv
```

`src/irl_board.py` is a library used inside `knn_router`; there is no standalone analysis run.

## Notes

- **Clock channel.** `%clk` is not carried into the JSONL, so `moves-seconds` is zero and
  the time head receives no signal.
- **Provenance.** Every fine-tune records its git revision, input-split and checkpoint
  SHA-256, and environment in `<PLAYER>_lora_stats.jsonl`.
- **Paths.** Artifact locations are declared once in `src/paths.py`; all stages run from
  the repository root.

## Attribution

ALLIE is a third-party project — © 2024 Yiming Zhang, MIT License —
[github.com/ippolito-cmu/allie](https://github.com/ippolito-cmu/allie). Its code lives in
`src/allie/` after cloning and is **not** redistributed here.

## License

MIT — see `LICENSE`.

## Citation

```bibtex
@inproceedings{zhang2025allie,
  title     = {Human-Aligned Chess With a Bit of Search},
  author    = {Zhang, Yiming and Jacob, Athul Paul and Lai, Vivian and Fried, Daniel and Ippolito, Daphne},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}
```
