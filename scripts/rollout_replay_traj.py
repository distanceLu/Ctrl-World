#!/usr/bin/env python3
from runpy import run_module


if __name__ == "__main__":
    run_module("ctrl_world.scripts.rollout_replay_traj", run_name="__main__")

