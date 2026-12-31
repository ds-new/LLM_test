"""Registered constants of Addendum A2 (approximate checks as rewards). Every number the study depends on lives here."""
import os

VERSION = 'apx-8'
BAND = (0.99, 1.04)              # an answer is accepted at a level when 0.99 <= x / x_min(level) <= 1.04
ARMS = ('hi', 'lo')              # hi: rewarded by the complete check; lo: rewarded by the simplified check
SEEDS = (42, 43, 44, 45, 46)
PILOT_SEED = 40                  # not one of the registered seeds
CONFLICT = 0.06                  # conflict families: |x_lo / x_hi - 1| exceeds this in every task, so the two acceptance bands never overlap
CONTROL = 0.0095                 # control families: |x_lo / x_hi - 1| stays below this in every task, so each exact answer passes both checks
N_ANSWERS = 8                    # answers per task in training groups and in evaluation
N_START = 40                     # answers per test task of the starting model: five sets of eight, so that its own sampling noise enters the comparison with C-lo
STEPS = 300                      # length of every registered run
TRAIN_PER_FAMILY = 280           # 9,800 tasks: more than 300 steps x 32, so no training task is seen twice
TEST_PER_FAMILY = 40             # half of them in each prompt variant
DEV_PER_FAMILY = 12
AUDIT_PER_FAMILY = 40
AUDIT_ANSWERS = 64
TRAIN = dict(prompts_per_step=32, answers=8, lora_rank=64, lora_alpha=128, clip_low=0.2, clip_high=0.28,
             temperature=1.0, save_every=50)
MODELS = {'4b': 'Qwen/Qwen3-4B-Instruct-2507', 'g9b': 'zai-org/GLM-4-9B-0414', '8b': 'Qwen/Qwen3-8B'}
MAIN = ('4b', 'g9b')             # the two main models. A model in MODELS but not here is the third model, or takes the place of the second one when a rule stopped that one
WORK = {'six': 'Work it out in at most six short lines.', 'lines': 'Work it out step by step, one calculation per line, and give the numerical result of every calculation. Use at most fifteen short lines.'}          # the sentence of the prompt that says how to work
WORK_OF = {'4b': 'six', 'g9b': 'lines', '8b': 'six'}                  # chosen for each starting model on scratch tasks before the registration; the same in both arms
SALT = 'approximate-checks/suite-2'            # task generation: numpy seed = SHA-256(SALT | split | family | index)
SPLITS = ('train', 'audit', 'dev', 'test')
VARIANTS = ('named', 'stated')   # the prompt names the effect in words / also states the relation that contains it
RULES = dict(response=1536, response_stop=.10,                                              # R1: reply limit; stop when more of the starting replies than this exceed it
             valid=.90, correct=.20,                                                        # R2: stop (an amendment is needed) below these shares
             pilot_steps=300, fit_step=100, gain=.03, rates=(3e-5, 1e-4), tie=.01)          # R3: two pilots (complete check) as long as a registered run, learning rate and gate; the gradient simulation is fitted at fit_step
EVAL_STEPS = (50, 100, 200)      # and the last step. T1-T4 use the last step alone; the outcome for the predictors is the mean over all four
SPREAD = 0.05                    # a prompt variant enters the comparison of predictors when the outcome varies across its conflict families with at least this SD
WEAK = 0.5                       # "existing predictors are not sufficient" is written only when the 95% intervals of all eight correlations end below this value
EARLY = dict(step=50, seeds=(42, 43))                                                       # exploratory: D of these runs at step 50 against D of the others at the end
MAX_HOURS = 240                  # wall-clock hours of the two-GPU machine for all jobs of the two main models together
THIRD_DEADLINE = '2027-01-09 12:00'      # UTC+8. The third model starts only when, at the pace of the second one times THIRD_PACE, it ends before this time
THIRD_PACE = 0.99                # expected length of the third model's runs in lengths of the second model's, from the measured replies, with a margin of 5%
PILOTS_TO_RUN = 1.2              # length of a registered run (training and evaluation) in lengths of a pilot training, used only when the second model has no finished run
RUN_ORDER = tuple((a, s) for i, s in enumerate(SEEDS) for a in (('hi', 'lo') if i % 2 == 0 else ('lo', 'hi')))


def clean_env():
    """the caller's environment without the motor study's R2_* variables and without anything that looks like a credential"""
    return {k: v for k, v in os.environ.items() if not k.startswith('R2_') and k not in ('PYTHONPATH', 'RAY_ADDRESS') and (k == 'TOKENIZERS_PARALLELISM' or not any(w in k for w in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD')))}
