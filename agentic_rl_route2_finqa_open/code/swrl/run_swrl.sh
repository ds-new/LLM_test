#!/bin/bash
# RL on ScienceWorld (T: CREDIT=traj, S: CREDIT=step + phase baseline). See sw_launch.sh for the variables.
KIND=rl exec bash "$(dirname -- "${BASH_SOURCE[0]}")/sw_launch.sh" "$@"
