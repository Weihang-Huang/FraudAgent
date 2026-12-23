"""Central configuration. Every number that affects a result lives here so that
it can be reported in the paper and changed from the command line."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- temporal split (Sparkov / Kaggle "fraud-detection") -------------------
    train_end: str = "2020-01-01"      # rows before this date train the scorer
    # validation = rows from train_end to the end of fraudTrain.csv
    # test       = fraudTest.csv (2020-06-21 .. 2020-12-31), untouched until the end

    # --- routing band ----------------------------------------------------------
    block_precision: float = 0.95      # auto-block threshold: validation precision >= this
    miss_tolerance: float = 0.02       # auto-approve threshold: <= 2% of validation fraud below it
    band_budget: float = 0.03          # target share of traffic for the agent (isotonic ties can make the
                                       # realised share larger; the realised share is reported)
    scorer: str = "hgb"                # "hgb" (gradient boosting) or "rf" (random forest, as in our earlier study)

    # --- cost model (currency units) ------------------------------------------
    cost_false_block: float = 10.0     # legitimate transaction blocked
    cost_false_challenge: float = 2.0  # legitimate transaction sent to step-up authentication
    cost_agent_call: float = 0.05      # inference cost per agent case (set from real token prices)
    # a missed fraud costs the transaction amount

    # --- agent -----------------------------------------------------------------
    max_steps: int = 5                 # tool calls allowed before a final answer is forced
    min_grounding: float = 0.75        # share of evidence items that must match tool output
    min_supported: int = 1             # at least this many evidence items must be supported
    temperature: float = 0.0

    # --- evaluation ------------------------------------------------------------
    bootstrap_reps: int = 1000
    seed: int = 7
    max_agent_cases: int = 0           # 0 = no cap; otherwise cap for pilot runs / budget

    tool_names: tuple = field(default=("recent_transactions", "velocity", "geo_check",
                                       "amount_profile", "merchant_profile"))
