#!/usr/bin/env python3
"""Scheme B: train Ctrl-World with skip augmentation and composed VLA deltas.

This entry point keeps the original train_wm.py sampling defaults:
future skip in {1, 2}, history stride skip*4, and a 15% probability of
collapsing history to the anchor frame. Single-step VLA actions are composed
over every sampled frame interval before being used as model conditions.
"""

import json
import os
import random
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

import ctrl_world.scripts.train_wm_accerl_pt as base


class IntervalActionDataset(base.AcceRLWindowDataset):
    """AcceRL dataset that composes deltas between adjacent sampled frames."""

    def __init__(
        self,
        args: Any,
        mode: str,
        entries: Sequence[Dict[str, Any]],
        norm_stats: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        if str(args.condition_mode) != "action":
            raise ValueError("IntervalActionDataset requires --condition_mode action.")

        target_choices = tuple(int(x) for x in args.skip_choices)
        target_multiplier = int(args.skip_his_multiplier)
        target_zero_prob = float(args.skip_his_zero_prob)
        needs_stats = str(args.normalize_condition) == "bounds" and norm_stats is None
        temporary_stats = (
            {"p01": np.zeros(7, dtype=np.float32), "p99": np.ones(7, dtype=np.float32)}
            if needs_stats
            else norm_stats
        )

        # Let the frame-aligned base class initialize storage without triggering
        # its intentional skip>1 guard. This subclass supplies interval composition.
        args.skip_choices = (1,)
        args.skip_his_multiplier = 1
        args.skip_his_zero_prob = 0.0
        try:
            super().__init__(args, mode, entries, norm_stats=temporary_stats)
        finally:
            args.skip_choices = target_choices
            args.skip_his_multiplier = target_multiplier
            args.skip_his_zero_prob = target_zero_prob

        self.skip_choices = target_choices
        self.skip_his_multiplier = target_multiplier
        self.skip_his_zero_prob = target_zero_prob
        self.norm_stats = norm_stats
        if needs_stats:
            self.norm_stats = self._compute_norm_stats()

    def _sample_interval_indices(
        self,
        entry: Dict[str, Any],
        sample: Dict[str, Any],
        valid: np.ndarray,
        rng: Any = random,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if valid.size < 1:
            raise ValueError("Cannot sample from an empty valid frame set.")
        frame_ids = entry.get("frame_ids")
        if not frame_ids:
            raise KeyError(f"Missing frame_ids in metadata entry for {entry.get('path')}")

        skip = rng.choice(self.skip_choices)
        skip_his = int(skip * self.skip_his_multiplier)
        if rng.random() < self.skip_his_zero_prob:
            skip_his = 0

        frame_now_abs = int(frame_ids[0])
        anchor_positions = np.flatnonzero(valid == frame_now_abs)
        if anchor_positions.size != 1:
            raise ValueError(
                f"Anchor frame {frame_now_abs} is not a unique valid frame in {entry.get('path')}"
            )
        frame_now = int(anchor_positions[0])

        positions = [
            int(frame_now - i * skip_his)
            for i in range(int(self.args.num_history), 0, -1)
        ]
        positions.append(frame_now)
        positions.extend(
            int(frame_now + i * skip)
            for i in range(1, int(self.args.num_frames))
        )
        positions = np.clip(np.asarray(positions, dtype=np.int64), 0, valid.size - 1)

        start_positions = np.empty_like(positions)
        start_positions[0] = max(0, int(positions[0]) - skip_his)
        start_positions[1:] = positions[:-1]
        return valid[positions], valid[start_positions]

    @staticmethod
    def _compose_action_interval(actions: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        if end_idx < start_idx:
            raise ValueError(f"Action interval must be forward, got {start_idx} -> {end_idx}")
        if not 0 <= start_idx < actions.shape[0] or not 0 <= end_idx < actions.shape[0]:
            raise IndexError(
                f"Action interval {start_idx} -> {end_idx} is outside sequence length {actions.shape[0]}"
            )

        composed = np.zeros(7, dtype=np.float32)
        composed[6] = float(actions[end_idx, 6])
        if end_idx == start_idx:
            # skip_his=0 and boundary-clipped repeats represent no motion.
            return composed

        interval = actions[start_idx + 1 : end_idx + 1]
        composed[:3] = interval[:, :3].sum(axis=0, dtype=np.float64).astype(np.float32)
        rotation = Rotation.identity()
        for delta_rotvec in interval[:, 3:6]:
            rotation = Rotation.from_rotvec(delta_rotvec.astype(np.float64)) * rotation
        composed[3:6] = rotation.as_rotvec().astype(np.float32)
        return composed

    def _compose_conditions(
        self,
        actions: np.ndarray,
        start_ids: np.ndarray,
        end_ids: np.ndarray,
    ) -> np.ndarray:
        return np.stack(
            [
                self._compose_action_interval(actions, int(start_idx), int(end_idx))
                for start_idx, end_idx in zip(start_ids, end_ids)
            ],
            axis=0,
        )

    def _compute_norm_stats(self) -> Dict[str, np.ndarray]:
        values = []
        rng = random.Random(int(getattr(self.args, "split_seed", 7)))
        for entry in tqdm(self.entries, desc=f"Scanning {self.mode} composed-action stats"):
            sample = self._load_sample(entry["path"])
            valid = base._valid_indices(sample["mask"])
            end_ids, start_ids = self._sample_interval_indices(entry, sample, valid, rng=rng)
            values.append(
                self._compose_conditions(
                    np.asarray(sample["actions_continuous"], dtype=np.float32),
                    start_ids,
                    end_ids,
                )
            )
        if not values:
            raise ValueError("Cannot compute composed-action normalization stats from empty sample set.")
        data = np.concatenate(values, axis=0).astype(np.float32)
        return {
            "p01": np.percentile(data, 1, axis=0).astype(np.float32),
            "p99": np.percentile(data, 99, axis=0).astype(np.float32),
        }

    def save_norm_stats(self, path: str) -> None:
        if self.norm_stats is None:
            return
        payload = {
            "condition_mode": self.condition_mode,
            "normalize_condition": self.normalize_condition,
            "skip_choices": list(self.skip_choices),
            "skip_his_multiplier": self.skip_his_multiplier,
            "skip_his_zero_prob": self.skip_his_zero_prob,
            "compose_interval_actions": True,
            "condition_p01": self.norm_stats["p01"].tolist(),
            "condition_p99": self.norm_stats["p99"].tolist(),
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp-{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        os.replace(tmp_path, path)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        entry = self.entries[index]
        sample = self._load_sample(entry["path"])
        valid = base._valid_indices(sample["mask"])
        end_ids, start_ids = self._sample_interval_indices(entry, sample, valid)
        condition = self._compose_conditions(
            np.asarray(sample["actions_continuous"], dtype=np.float32),
            start_ids,
            end_ids,
        )
        if self.normalize_condition == "bounds":
            assert self.norm_stats is not None
            condition = base._normalize_bound(
                condition,
                self.norm_stats["p01"],
                self.norm_stats["p99"],
            )
        return {
            "pixel": self._prepare_pixels(sample, end_ids),
            "action": torch.from_numpy(condition.astype(np.float32)),
            "text": str(sample.get("instruction", "")),
            "path": entry["path"],
        }


def _has_option(name: str) -> bool:
    return any(argument == name or argument.startswith(f"{name}=") for argument in sys.argv[1:])


def _add_default(name: str, value: str | None = None) -> None:
    if _has_option(name):
        return
    sys.argv.append(name)
    if value is not None:
        sys.argv.append(value)


if __name__ == "__main__":
    _add_default("--skip_choices", "1,2")
    _add_default("--skip_his_multiplier", "4")
    _add_default("--skip_his_zero_prob", "0.15")
    _add_default("--tag", "libero_vla_delta_interval_finetune")
    base.AcceRLWindowDataset = IntervalActionDataset
    base.main(base.parse_args())
