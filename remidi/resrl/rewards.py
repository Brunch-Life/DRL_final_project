from __future__ import annotations

import math


def smooth_key_reward(
    correct: float,
    wrong: float,
    w_correct: float = 2.0,
    bonus: float = 0.5,
    bonus_decay: float = 6.0,
    wrong_k: float = 10.0,
    wrong_center: float = 0.45,
    w_wrong: float = 1.2,
) -> float:
    """ReMIDI smooth key reward used by the residual-RL environment.

    `correct` is a smooth recall-like score in [0, 1].
    `wrong` is the per-frame false discovery rate in [0, 1].
    The wrong-key penalty is gated by `correct`: early in learning the
    policy is encouraged to discover target keys; once it presses correct
    keys reliably, wrong notes become more costly.
    """

    correct = min(1.0, max(0.0, float(correct)))
    wrong = min(1.0, max(0.0, float(wrong)))
    wrong_weight = 1.0 / (1.0 + math.exp(-wrong_k * (correct - wrong_center)))
    return (
        w_correct * correct
        + bonus * correct * math.exp(-bonus_decay * wrong)
        - w_wrong * wrong_weight * wrong
    )

