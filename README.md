# FraudAgent

Code, prompts and run outputs for the paper

> **Collaborative Deferral in Cost-Sensitive Fraud Triage: A Routing Model and an
> Evaluation with Language-Model Investigators**

The paper formulates the division of labour among a calibrated machine-learning scorer, a
tool-using language-model investigator, a deterministic verifier and a human analyst as a
cost-sensitive routing problem with a precision floor and a referral budget, solves the
two-threshold version exactly, and evaluates the resulting policies on four datasets.

## Layout

| Path | Contents |
| --- | --- |
| `fraudagent/` | The pipeline package: causal features and scorer (`features.py`, `prepare.py`, `scorer.py`, `nn_scorer.py`, `seq_scorer.py`), the router and experiment driver (`run_experiment.py`), the agent (`agent.py`, `llm.py`, `tools.py`, `journal.py`, `cache.py`), the grounding verifier (`verifier.py`) and the metrics (`metrics.py`). The system prompt is in `agent.py`; the prompt of every run is also stored as `PROMPT.txt` beside its results. |
| `tests/` | Unit tests: the no-future-information property of the tools, the verifier, journal and cache behaviour, dataset splits, and an offline rule-based test double (`--backend mock`, not a language model). |
| `scripts/` | `fill_paper.py` writes a run's `results.json` into a template document; `generate_cardsim.py` and `make_synthetic.py` produce the CardSim and synthetic inputs; `build_sparkov_features.py` builds the 63-column enriched Sparkov feature table; `routing_analysis.py` implements the exact two-threshold search (Algorithm 4) and the q x r grids; `routing_replay.py` replays the frozen bands on the test rows (Table 15). |
| `results/agent_full_band/` | The three complete repeats of the full-band evaluation on the Sparkov main test split (1,368 band cases each, deepseek-v4.1-flash, 1 and 2 November 2026): per run `results.json`, `predictions.jsonl` (per-case decisions), `llm_cache.jsonl` (request and response journal), `traces.jsonl` (agent transcripts), `audit_sample.csv`, `PROMPT.txt`, `run_state.json` and `MANIFEST.json` with SHA-256 hashes; plus `three_repeat_summary.json`. |
| `results/agent_pilot/` | The 400-case Sparkov pilot with Qwen3.8-27B and the three 50-case FraudX pilots (Qwen3.8-27B, DeepSeek-V3.1, DeepSeek-V4.1-Flash). |
| `results/benchmark/` | `random_split_results.json` — the nine-model, four-dataset benchmark (F1, precision, recall, AP); `temporal_results.json` — the temporal-split results; `runs/` — the per-run result files behind them. |
| `results/universal/` | `ugbm_results.json` — zero-shot transfer, gated transfer and the low-label curve. |
| `results/routing/` | `scores_val_test.npz` — calibrated scores, labels and amounts of the validation and test rows; `policies_model.json` — exact search and policy comparison over the q x r grid; `replay_observed.json` — observed replay of the frozen bands; `grid_with_floor.json` and `grid_share_nofloor_fine.json` — the surfaces plotted in Figs. 3 and 4; `grid_saving_nofloor.json` — the floor-free saving surface. |
| `results/cardsim_manifest.json` | Parameters and SHA-256 hashes of the generated CardSim files (seed 7, 5,000 payers, 540 days, 0.5% fraud). |
| `requirements.txt` | Python dependencies. |

## Data

The public datasets are not redistributed here:

- Sparkov simulated transactions (Shenoy, 2020): https://www.kaggle.com/datasets/kartik2112/fraud-detection
- ULB credit-card fraud (Machine Learning Group - ULB, 2018): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- FraudX SimS (Baisholan et al., 2025): https://doi.org/10.1109/ACCESS.2025.3637828
- CardSim: generate with `python scripts/generate_cardsim.py --out data/cardsim --seed 7 --payers 5000 --days 540`
  (the hashes of the generated files are in `results/cardsim_manifest.json`).

## Reproducing the routing analysis

`scripts/routing_analysis.py` and `scripts/routing_replay.py` read the calibrated scores in
`results/routing/` and the enriched Sparkov table. Build the latter from the public CSV
files with

    python scripts/build_sparkov_features.py        # writes data/sparkov_enriched.parquet

then, from the repository root,

    python scripts/routing_analysis.py              # exact search, policy comparison, q x r grids
    python scripts/routing_replay.py                # observed replay of the frozen bands (Table 15)

Set `SPARKOV_PARQUET` to read the parquet from another path.

## Running the pipeline

    pip install -r requirements.txt
    python -m pytest -q
    python -m fraudagent.run_experiment --data-dir data --out results/my_run \
        --dataset sparkov --sparkov-split random --backend openai --model deepseek-v4.1-flash \
        --scorer lgbm --arms tools,notools,summary

With `--backend mock` the pipeline runs offline on a fixed-rule stand-in (not a language
model). API keys are read from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`OLLAMA_API_KEY`) and are not stored in this repository.
