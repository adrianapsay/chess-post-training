# Project notes

A short account of what we did and what we found. Settings live in `configs/` and setup is in the [README](../README.md).

## The question

Language models can talk about chess but play it badly, and they often suggest illegal moves. We wanted to know which post-training methods help a small open model (Gemma 4 E2B) and why. We compare SFT, DPO and RL on their own and in combination, changing one thing per model so each difference has a single cause. That gives 19 models.

## Data and evaluation

Training positions come from Lichess games played in September 2025. We kept games where both players were rated 2000+, with no bots, no bullet and a normal finish, and took the first 50,000 that passed. Three positions per game, skipping the opening, give 142,500 training positions paired with the move that was played.

We test on 1,000 Lichess puzzles split evenly across four rating bands, with 200 more for development. A puzzle has one winning move, so an answer is plainly right or wrong. No training position appears among the puzzles.

Two further tests came later. One uses 1,000 positions from held-out games, where we measure legality, how often the model matches Stockfish, centipawn loss and blunders. The other has every model play 50 games against a random mover and 50 against Stockfish at depth 1.

Every model gets the same prompt, a FEN plus a request for one move in UCI. Some models also see the list of legal moves. Decoding is greedy and Stockfish at depth 12 grades each answer.

## Methods

All three methods train a LoRA adapter on a 4-bit frozen model, which keeps every run on one GPU.

- **SFT** trains on a position and its target move. We varied the amount of data (20k or 100k), the target (the player's move or Stockfish's) and whether the prompt lists legal moves.
- **DPO** trains on pairs of a better and worse move. Our first version rejected random blunders. Later versions rejected the model's own mistakes, and one added the SFT loss back in.
- **RL (GRPO)** samples 8 answers per position and rewards each with Stockfish's score, giving −1 for an illegal move. We varied the KL penalty from 0 to 0.2 and tried a reward without the legality bonus.
- **Combinations** run DPO, RL, or both on top of `sft_legal_moves`.

Table 1 in [`results/figures/paper/`](../results/figures/paper/table1_models.md) lists every model with its scores.

## Findings

**1. What SFT sees matters most.** Listing legal moves took `sft_v1` from 7.8% to 13.2%, mostly by removing illegal answers. Without training, the list only brings the base model to 6.0%, close to a random legal move. More data helps a little on its own and more with the list. Together the two give 17.5%, better than every other model.

**2. The source of the target move doesn't matter.** Stockfish's moves and the players' moves differ in 57% of positions yet give the same accuracy at 20k and at 100k.

**3. DPO never beat its starting model.** It learns the preference but pushes both moves down, so the best move ends up less likely. Adding the SFT loss holds the best move in place, and accuracy only recovers to where it started.

**4. RL trades the best move for safer ones.** Every RL run lowered puzzle accuracy and drifted toward quiet pawn moves. A larger KL penalty shrinks the drift without bringing accuracy back. The same happens on the legal-move model, where illegal answers are already gone.

**5. Finding the best move and avoiding losses are separate skills.** The best puzzle model also matches Stockfish most often on game positions. The RL combinations lose the fewest centipawns and blunder the least (44–45%) while solving fewer puzzles.

**6. Full games barely separate the models.** No model beats Stockfish, and most games against a random mover end in draws. Only the rate of invalid moves differs.

## Limitations

- One seed per model, so gaps of 1 or 2 points are noise
- One small model that answers with a single move and no reasoning
- The legal-move list makes the task easier
- Compute differs between methods, so Table 1 reports training tokens
- DPO and RL were combined with the 20k legal-move model since `sft_100k_legal_moves` came later
- Later experiments were chosen after seeing earlier test results

## Paper figures

Notebook 16 draws all of these from the saved results. Upload the PDFs to Overleaf and use the PNGs for a quick look.

| In the paper | File |
|---|---|
| Fig. 1 | `fig1_models.pdf` |
| Table 1 | `table1_models.tex` |
| Fig. 2 | `fig2_effects.pdf` |
| Fig. 3 | `fig3_sft.pdf` |
| Fig. 4 | `fig5_rl.pdf` |
| Fig. 5 | `fig6_tradeoff.pdf` |
| Fig. 6 (appendix A) | `fig7_example.pdf` |
| Fig. 7 (appendix D) | `fig4_dpo.pdf` |

File numbers are older than the paper's numbering since the DPO figure moved to the appendix.
