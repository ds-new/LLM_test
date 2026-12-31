"""One training run of the third arm: the registered program apx.train with two changes, the name of the arm and the file of the reward function.
usage: python -m a3run.train_both --arm both --seed 42 --lr 3e-5 --model PATH --data DIR --run DIR --steps 300 --max-response 1536"""
import sys
from pathlib import Path

from apx import train

from .settings3 import ARM

REWARD = Path(__file__).resolve().parent / 'reward_both.py'
_values = train.values


def values(a):
    v = _values(a); old = v['custom_reward_function.path']
    if Path(old).name != 'verl_reward.py': raise SystemExit('refused: the registered settings name another reward file than expected')
    v['custom_reward_function.path'] = str(REWARD); return v


def install():
    train.ARMS = (ARM,); train.values = values          # the registered arms cannot be trained with this program


def main():
    install(); train.main()


if __name__ == '__main__': main()
