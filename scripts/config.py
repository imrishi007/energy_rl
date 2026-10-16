"""Shared configuration for the energy-rl battery-dispatch project.

Single source of truth for:
  - paths
  - the train / validation / test split (every method MUST use this)
  - battery physics constants (copied exactly from dqn_dispatch.py - do not change)
  - random seeds

Centralizing these keeps Q-learning, DQN and PPO strictly comparable.
"""
import os
import sys
from pathlib import Path

# --- make sibling modules importable regardless of the working directory ---
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "energy_year.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TRAINING_LOG = RESULTS / "training"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

for _d in (RESULTS, FIGURES, TRAINING_LOG, MODELS, DOCS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- split
# One year, hourly = 8760 rows = 365 days = 52 weeks + 1 day.
#   train: first 34 weeks          rows [0, 5712)
#   val:   next 6 weeks            rows [5712, 6720)
#   test:  last 12 weeks (+1 day)  rows [6720, 8760)
# The test set is byte-identical to the original 40w/12w protocol's test set.
HOURS_PER_WEEK = 7 * 24
TRAIN_WEEKS = 34
VAL_WEEKS = 6
TEST_WEEKS = 12

TRAIN_END = TRAIN_WEEKS * HOURS_PER_WEEK            # 5712
VAL_END = TRAIN_END + VAL_WEEKS * HOURS_PER_WEEK    # 6720
TEST_START = VAL_END                                # 6720
N_ROWS = 8760

# Day-level split (episodes are whole days); all three splits divide evenly by 24.
TRAIN_DAYS = (0, TRAIN_END // 24)                          # [0, 238)
VAL_DAYS = (TRAIN_END // 24, VAL_END // 24)                # [238, 280)
TEST_DAYS = (VAL_END // 24, N_ROWS // 24)                  # [280, 365)

# ---------------------------------------------------------------- seeds
SEEDS = [0, 1, 2, 3, 4]

# ------------------------------------------------- battery / physics ------
# EXACT copy of the constants used by the original scripts. Do not change.
CAP = 10.0          # kWh capacity
MAXP = 5.0          # kW max charge/discharge power
MIN_SOC, MAX_SOC = 0.10, 0.90
EFF = 0.90          # round-trip efficiency
DEGRADE = 0.40      # Rs/kWh throughput degradation penalty

ACTIONS = [-1, 0, 1]   # discharge / idle / charge
N_ACTIONS = 3
STATE_DIM = 8

# Feature scaling (used by make_features / day_features)
PRICE_SCALE = 12.0
SOLAR_SCALE = 6.0
LOAD_SCALE = 4.0
