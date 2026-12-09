# Evolutionary Prompt Search for Mental Health Classification

We evolve prompts for a frozen Qwen3.5-9B model to classify depression severity on DepSign and stress on Dreaddit. Both datasets contain Reddit posts.

## Experiments

The main DepSign study compared **19 methods × 2 label settings (binary and three-class) × 3 seeds = 114 runs**. Within each setting, all methods started with the same ten prompts and ran for ten generations. We selected prompts by macro-F1 on 100 search posts and evaluated the initial best prompt and each winner on 300 separate development posts.

| Method | Variants | What we compared |
|---|---:|---|
| Genetic algorithms | 8 | Evolve the instruction alone or all three fields (task description, label definitions and instruction). For each, compare roulette, random and tournament parents with elite survivors, plus roulette parents with tournament survivors. |
| Alternative search methods | 2 | Generate instructions independently or use textual differential evolution. |
| Error feedback | 2 | Use misclassified search posts to critique a parent prompt, then rewrite its instruction or all three fields. |
| Diversity-aware selection | 7 | Use NSGA-II to select for macro-F1 and novelty. Measure novelty with prediction disagreement, TF-IDF, BLEU or Jaccard distance, or combine disagreement 50/50 with each text distance. |

**Additional experiments**

- **DepSign pilots.** Random-label baselines, few-shot prompts, crossover settings, confusion-matrix-guided edits, survivor selection and longer feedback searches.
- **Dreaddit and transfer.** Standalone stress classification, transfer of fixed instructions in both directions, and joint NSGA-II search for one instruction maximizing both binary tasks’ macro-F1.
- **Label analysis.** We measured wording changes across generations. For seed 29 we scored the ancestor, the ancestor with evolved label definitions, and the full winner on the same 300 posts.

## Reproduce the Makefile experiment

**The Makefile demonstrates three-class DepSign component feedback** (`component_feedback`). Qwen rewrites the task description, label definitions and instruction together. Seeds 11, 29 and 47 each run for ten generations.

1. Unzip the project on Linux with GNU Make, Conda and a compatible NVIDIA GPU and driver. Include the model in `LLM/Qwen3.5-9B/` and the prepared DepSign data or the original `data/external/detecting-signs-of-depression-from-social-media-postings/dev.tsv`.
2. From the project root, run the commands below. Make sets up the `prompt-search` environment from `requirements-prompt-search.txt`. Initial installation needs internet access. Use a new work directory to start fresh or the same directory to resume.

   ```bash
   make prepare WORK_DIR=experiment/runs/fresh_run
   CUDA_VISIBLE_DEVICES=0 make reproduce WORK_DIR=experiment/runs/fresh_run OUTPUT_DIR=pipline_result_new
   ```

3. Compare `pipline_result_new/` with the supplied `pipline_result/`. Each contains four figures (evolution, F1 comparison, confusion matrices and label similarity), `best_prompt.json` and `summary.json`.
