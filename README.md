# Chess LLM post-training (CS 289A)

We post-train Gemma 4 E2B to play chess with SFT, DPO and RL, on their own and combined, and test all 19 models on 1,000 Lichess puzzles they never saw in training.

![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB)
![model](https://img.shields.io/badge/model-Gemma%204%20E2B-4285F4)
![methods](https://img.shields.io/badge/methods-SFT%20%C2%B7%20DPO%20%C2%B7%20RL-8a5cc7)
![best](https://img.shields.io/badge/best%20puzzle%20accuracy-17.5%25-eb6834)

<p align="center">
  <img src="results/figures/final/before_after_solved.gif" alt="The untrained base model and our best model answering the same chess puzzles, side by side" width="100%">
</p>
<p align="center"><em>The untrained base model (left) and our best model, <code>sft_100k_legal_moves</code> (right), on 30 puzzles the best model solves. <a href="results/figures/final/before_after_random.gif">These 20 are picked at random</a>.</em></p>

## What we found

- More SFT data and a list of legal moves in the prompt did the most. Together they lift puzzle accuracy from 7.8% to 17.5%, where a random legal move gets 5.6%.
- None of the 11 DPO and RL runs beat the SFT model it started from on puzzles. RL drifts toward quiet pawn moves and misses mates in one.
- RL does make the fewest blunders in ordinary game positions (44–45% of moves against 56% for its starting model).

The [project notes](docs/project_notes.md) explain the experiments and findings in more detail. There's also a [video presentation](https://drive.google.com/file/d/1ST-EnUCnlewUk0_2DUD1VQm-IntKjYBr/view?usp=sharing).

## Setup

You need an NVIDIA GPU with 12 GB or more for anything that runs the model. A Mac is fine for the data pipeline and tests.

On Windows with a GPU

```bash
git clone https://github.com/adrianapsay/chess-post-training.git
cd chess-post-training
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
setx STOCKFISH_PATH "C:\path\to\stockfish.exe"
```

Get Stockfish from [stockfishchess.org](https://stockfishchess.org/download/) and open a new terminal after `setx`.

On a Mac

```bash
brew install stockfish
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

On Databricks, open the shared Git folder, pick **Serverless GPU → Small (1xA10)** and click **Run all**. The first cell installs whatever Databricks is missing. Long runs work better as a Job. Commit only `results/` from Databricks, since committing a notebook there wipes its outputs on GitHub.

Data and checkpoints aren't on GitHub. Notebook 01 rebuilds the data, and trained adapters live on the team drive.

## Notebooks

Run them in order. Notebooks 08 to 15 have a `QUICK_CHECK` flag for a short dry run that saves nothing.

| Notebook | What it does |
|---|---|
| 00 | Checks libraries, GPU and Stockfish |
| 01 | Builds training positions and puzzle sets |
| 02 | Grades the untrained model |
| 03 | Trains and grades `sft_v1` |
| 04 | Builds DPO pairs and the RL reward |
| 05 | Trains and grades `dpo_v1` |
| 06 | Trains and grades `grpo_v1` |
| 07 | Analyses the first four models |
| 08 | SFT on Stockfish's moves |
| 09 | DPO on the model's own mistakes, with and without SFT loss |
| 10 | RL with a KL penalty and a new reward |
| 11 | Every model on held-out game positions and in full games |
| 12, 12b | SFT on 100k positions (player's and Stockfish's moves) |
| 13, 13b | Legal moves in the prompt, at 20k and 100k positions |
| 14 | RL with larger KL penalties |
| 15 | DPO and RL on top of the legal-move SFT model |
| 16 | Final comparison and the paper's figures |

## Where things are

| Path | Contents |
|---|---|
| `configs/` | Every setting |
| `src/chesslm/` | Shared code |
| `tests/` | Unit tests |
| `data/eval/` | Frozen test puzzles, positions and openings |
| `results/summary.csv` | One row per model |
| `results/<model>.json` | Every graded answer |
| `results/figures/<run>/` | Figures and tables for each experiment |
| `results/figures/paper/` | The paper's figures and Table 1 |

## If something breaks

| Problem | Fix |
|---|---|
| CUDA out of memory | Lower `batch_size` in `configs/eval.yaml` or `configs/sft.yaml` |
| Setup check says CPU only | Reinstall torch with the line above |
| Stockfish not found | Check `STOCKFISH_PATH` and restart VS Code |
| Model download stalls | Delete the `.incomplete` file in the Hugging Face cache and `setx HF_HUB_DISABLE_XET 1` |
| Windows blocks a pandas DLL | `pip install pandas==2.3.3` |

## Team

Adrian, Hannah and Nathan. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
