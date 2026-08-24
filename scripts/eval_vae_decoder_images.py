#!/usr/bin/env python3
import sys
from pathlib import Path
from runpy import run_module

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run_module("ctrl_world.scripts.eval_vae_decoder_images", run_name="__main__")
