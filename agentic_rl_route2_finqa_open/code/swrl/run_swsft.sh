#!/bin/bash
# SFT on ScienceWorld demonstrations (TRAIN_DATA = sw_sft.py output). See sw_launch.sh for the variables.
KIND=sft exec bash "$(dirname -- "${BASH_SOURCE[0]}")/sw_launch.sh" "$@"
