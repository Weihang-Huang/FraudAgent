# FraudAgent: scorer, router, tool-using agent, grounding verifier

The `fraudagent` package accompanying the paper *Collaborative Deferral in Cost-Sensitive Fraud
Triage: A Routing Model and an Evaluation with Language-Model Investigators*. It does four things
in order:

1. **Scorer** – a gradient-boosted (or random-forest) model on causal features, calibrated with isotonic regression.
2. **Router** – two thresholds chosen on a later validation slice. Clear cases are decided by the scorer; the band in between goes to the agent.
3. **Agent** – an LLM that may call five read-only tools (`recent_transactions`, `velocity`, `geo_check`, `amount_profile`, `merchant_profile`). Each tool is bound to one transaction and can only see that card's earlier rows. No labels, no other cards.
4. **Verifier** – plain code. An agent answer is accepted only if every number it cites as evidence appears in what the tools returned. Otherwise the scorer's own decision is used.

The pipeline is tested (`python -m pytest -q`) on a small synthetic file and with a rule-based stand-in (`--backend mock`).
The stand-in is **not** a language model, and numbers from the synthetic data mean nothing scientifically.
Full-band results with a real LLM on the real Sparkov main test split now exist in
`results/agent_full_band/run{1,2,3}` (three complete repeats, deepseek-v4.1-flash,
1,368 band cases each). Each run stores `results.json`, `predictions.jsonl`,
`llm_cache.jsonl`, `traces.jsonl`, `audit_sample.csv` and `MANIFEST.json` for
retrospective audit. The 400-case Sparkov pilot (Qwen3.8-27B) and the three 50-case FraudX pilots are in `results/agent_pilot/`.

## Run it

```bash
pip install -r requirements.txt
# 1. Get the data (Kaggle account needed): https://www.kaggle.com/datasets/kartik2112/fraud-detection
#    Put fraudTrain.csv and fraudTest.csv in ./data
# 2. Set a key for the model you want to evaluate
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY=...

# 3. Pilot first (about 300 agent cases) to check cost and behaviour
python -m fraudagent.run_experiment --data-dir data --out runs/pilot \
       --backend anthropic --model <model-id> --max-agent-cases 300 --workers 4

# 4. Full run (agent sees the whole band) - set --cost-agent-call to your measured cost per case
python -m fraudagent.run_experiment --data-dir data --out runs/full \
       --backend anthropic --model <model-id> --workers 8 --cost-agent-call 0.02

# Optional: random forest as the scorer (the model from the earlier paper), or hide the score from the LLM
python -m fraudagent.run_experiment ... --scorer rf
python -m fraudagent.run_experiment ... --hide-score

# 5. Put the numbers into the paper
python scripts/fill_paper.py results/agent_full_band/run1/results.json template.docx filled.docx
```


### Sparkov main random split (full LLM band)

The nine-model benchmark uses a random 70/15/15 split. To run the LLM evaluation
on exactly that test set (277,860 rows; 1,368 band cases with the default LightGBM
scorer), use:

```bash
python -m fraudagent.run_experiment --data-dir data --dataset sparkov \
  --sparkov-split random --out results/agent_full_band/run1 \
  --backend openai --model deepseek-v4.1-flash --scorer lgbm \
  --arms tools,notools,summary --max-agent-cases 0 \
  --max-tokens 2500 --max-steps 5 --bootstrap-reps 1000
```

Set `OPENAI_BASE_URL=https://opencode.ai/zen/go/v1` and `OPENAI_API_KEY` in the
environment. The OpenAI-compatible backend adds the required
`x-opencode-session` header automatically when the base URL contains
`opencode.ai`. The split leaves the unused 15% block from the benchmark code
untouched; the test mask is identical to the one used by the other methods.

### FraudX SimS and CardSim

```bash
# FraudX: fold 1-4; the CSV is data/FraudX_SimS.csv
python -m fraudagent.run_experiment --dataset fraudx --fold 1 \
  --data-dir data --out runs/fraudx_f1 \
  --backend ollama --model deepseek-v4.1-flash --max-agent-cases 500

# CardSim: public-domain Bayesian simulator
pip install "git+https://github.com/jeffallen13/cardsim.git"
python scripts/generate_cardsim.py --out data/cardsim --seed 7 --payers 5000 --days 540
python -m fraudagent.run_experiment --dataset cardsim \
  --data-dir data/cardsim --out runs/cardsim_full \
  --backend ollama --model deepseek-v4.1-flash --max-agent-cases 2000
```

Ollama uses `OLLAMA_API_KEY` from the environment. Never store the key in the
repository or in run artifacts.

All LLM calls are serialised through `cache/llm_request.lock`: exactly one
network request is in flight across every thread and every experiment process.
The cache key and `llm_cache.jsonl` format are unchanged, so existing journals
resume without re-billing completed turns. Set `FRAUDAGENT_LLM_LOCK` to override
the lock path.

Outputs in the run folder: `results.json` (every metric with 95% card-level bootstrap intervals), `traces.jsonl` (full agent transcripts), `audit_sample.csv` (100 cases for analysts to rate: decision correct, rationale useful, rationale faithful; the label column is hidden until they finish).

## Resumable runs (predictions are durable)

Every completed band case is appended to `predictions.jsonl` and flushed to disk
(`fsync`) before the worker moves on. This means:

* **Crash / kill / quota stop:** rerun the same command with the same `--out`.
  Completed cases are reconstructed from the journal and **never billed again**.
* `llm_cache.jsonl` stores every successful LLM request keyed by model, prompt and
  full message history. A crash in the middle of a case replays completed turns
  without a network call; at most the single in-flight request per worker is lost.
* Prepared features, split masks, calibrated scores and band edges are cached
  under `cache/` for FraudX and CardSim, keyed by file SHA-256, code hash and
  split specification.
* `run_state.json` pins the model, prompt, data fingerprint and routing band. If
  any of these change, resume is refused (use `--no-resume` to archive the old
  journal and start fresh).
* `progress.json` reports completed/remaining cases, throughput and ETA; it is
  rewritten every `--progress-every` cases (default 50).
* `--max-new-cases N` stops gracefully after N new cases in a launch. Use it to
  stay inside a provider's session quota.
* Transient rate limits are retried with exponential backoff. A provider
  *session usage limit* stops the run with exit code 2 after flushing the
  journal; resume later with the same command.
* If a launch ends early, metrics are written to `results_partial.json` and
  `traces_partial.jsonl` with `"partial": true`; `results.json` is written only
  when every band case is complete.


## Things to keep in mind

* The split is temporal: train before 2020-01-01, validation 2020-01-01 to the end of `fraudTrain.csv`, test is `fraudTest.csv`. Calibration uses the first half of validation and thresholds the second half.
* Age and gender are not model inputs. Names, street, job, and card number are never shown to the LLM (the card is not even pseudonymised in the prompt; the agent never needs it).
* Sparkov prefixes every merchant name with `fraud_`. The prompt strips it so the model cannot read the label from the name.
* `cost_agent_call` should come from your actual token prices and measured tokens (`agent_diagnostics` in `results.json`). The default of 0.05 is a placeholder.
* Bootstrap resamples cards, not rows, because transactions on one card are dependent. 1,000 repetitions on the full test set take a while; use `--bootstrap-reps 200` for pilots.
* Temperature is 0, but hosted models are not perfectly deterministic. Report the model id, date of the run and number of repetitions you actually did.
* If you change the prompt in `agent.py`, report it. The exact prompt used in the paper is in Appendix A.
* Run-to-run variation: repeat `--max-agent-cases 2000` three times with different `--out` folders (the sample is seeded, so the same cases are re-run) and report the spread of cost and F1 across the three `results.json` files.
