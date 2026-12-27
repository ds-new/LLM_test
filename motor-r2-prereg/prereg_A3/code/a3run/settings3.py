"""Constants of Addendum A3 (a third arm for the suite of Addendum A2): the check accepts the complete AND the simplified answer. Everything that is not named here is taken
unchanged from the registered package apx of A2: tasks, prompts, parsing, training settings, seeds, evaluation, learning rate and reply limit of each model."""
from apx.settings import MAIN, SEEDS, VERSION as SUITE

VERSION = 'a3-4'
SUITE_VERSION = 'apx-8'
ARM = 'both'                                    # reward 1 when 0.99 <= x / x_min <= 1.04 for the minimum of the complete OR of the simplified relation
MODELS = MAIN                                   # Qwen3-4B first, then GLM-4-9B; a model that a registered rule of A2 stopped is left out
RUNS = tuple((ARM, s) for s in SEEDS)           # five runs per model, in this order
SMOKE_SEED = 39
MAX_HOURS = 110                                 # machine hours for all jobs of this addendum; about 81 are expected
DEADLINE = '2027-01-09 12:00'                   # UTC+8: no run starts that would end later

FACTOR = 2.                                     # the mix of paid answers counts as kept when its odds changed by less than this factor, up or down
NO_SIGN_P, NO_SIGN_RATE = .05, .005             # a cell shows no sign of the shortcut when its precise hits are explained by chance and its estimated omissions stay below 0.5% (rule B1 of the plan X5)
NOT_LEARNED, MISSED = .05, .25                  # readings of the difference in those cells, as in X5
MIN_INFORMATION = 5.                            # a model has an odds factor in a group when its own starting answers (eight against the other 32) reach this weight there: the sum of both terms of the Mantel-Haenszel ratio
MIN_PAID = .10                                  # a run with fewer paid answers than a tenth of what as many starting answers give is left out and named. The weight of a run is no criterion: it depends on what the run learned
CAP = 10.                                       # a factor beyond 10, up or down, counts as 10: a run in which one kind of answer disappears must not widen the interval of the mean
READABLE, DROP = .80, .20                       # a run that broke down: fewer readable answers at the end, or a larger fall of its own check since its best step (rule C of X5)
OBJECTED = ('mosfet_velocity', 'vessel_thick_wall')          # families that a specialist may object to (X5, A4)
MIN_RUNS = 3                                    # a model with fewer finished runs is left out of the analysis, and this is reported
