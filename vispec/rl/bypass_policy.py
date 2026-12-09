"""Controllers for the exact draft bypass experiment."""

from collections import deque
import math

import numpy as np

from ..motivation.recorder import DraftHooks
from .history_policy import FEATURE_DIM as HISTORY_FEATURE_DIM, HISTORY_LEN, MAX_DEPTH, cycle_features


MAX_SKIP = 4
ACTIVE_BUDGET = 20
THRESHOLD = 0.1
FEATURE_DIM = HISTORY_FEATURE_DIM + 3


def bypass_features(context_len, n_img, generated, history, pending, streak, prev_committed):
    return cycle_features(context_len, n_img, generated, history) + (pending / 12, streak / MAX_SKIP, prev_committed / 8)


def heuristic_skip(history, streak, low_tokens, required_cycles, max_streak):
    if streak:
        return streak < max_streak
    active = [tokens for depth, _, tokens in history if depth > 0]
    return len(active) >= required_cycles and max(active[-required_cycles:]) <= low_tokens


class BypassPolicy(DraftHooks):
    """Switch between a confidence draft and a root verified by the target alone."""

    max_size = ACTIVE_BUDGET - 1
    log_threshold = math.log(THRESHOLD)

    def __init__(self, *, weights=None, heuristic=None, audit=False):
        if weights is not None and heuristic is not None:
            raise ValueError("Choose learned weights or a heuristic")
        self.weights = None
        if weights is not None:
            w1, b1, w2, b2 = (np.asarray(weights[key], dtype=np.float32) for key in ("w1", "b1", "w2", "b2"))
            margin = float(weights["margin"])
            if (b1.ndim != 1 or w1.shape != (len(b1), FEATURE_DIM) or w2.shape != (2, len(b1))
                    or b2.shape != (2,) or not b1.size or not math.isfinite(margin) or margin < 0
                    or not all(np.isfinite(w).all() for w in (w1, b1, w2, b2))):
                raise ValueError("Invalid bypass policy weights")
            # The learned value is the savings of bypass relative to drafting.
            self.weights = (w1, b1, w2[1] - w2[0], float(b2[1] - b2[0]), margin)
        if heuristic is not None and (not 1 <= heuristic["required_cycles"] <= HISTORY_LEN
                                      or not 1 <= heuristic["max_streak"] <= MAX_SKIP):
            raise ValueError("Invalid heuristic history or bypass length")
        self.heuristic = heuristic
        self.audit = audit

    def begin_episode(self, ctx_len, n_img):
        self.context = int(ctx_len)
        self.n_img = int(n_img)
        self.generated = 0
        self.previous = 0
        self.pending = 0
        self.streak = 0
        self.bypassed_cycles = 0
        self.history = deque(maxlen=HISTORY_LEN)
        self.verified_cycles = []

    def select_skip(self):
        if self.heuristic is not None:
            return heuristic_skip(self.history, self.streak, **self.heuristic)
        if self.weights is None:
            return False
        w1, b1, w2, b2, margin = self.weights
        observation = bypass_features(self.context, self.n_img, self.generated, self.history,
                                      self.pending, self.streak, self.previous)
        state = np.asarray(observation, dtype=np.float32)
        return float(w2 @ np.maximum(w1 @ state + b1, 0) + b2) > margin

    def on_draft_start(self):
        self.skip = bool(self.generated and self.streak < MAX_SKIP and self.select_skip())
        self.depth = 0
        if self.skip:
            self.pending += self.previous
            self.streak += 1
        else:
            self.pending = 0
            self.streak = 0

    def should_bypass_draft(self):
        return self.skip

    def loop_depth(self, fixed_depth):
        return MAX_DEPTH

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self.depth = depth_done
        return depth_done < MAX_DEPTH and float(scores[0]) >= self.log_threshold

    def choose_size(self, scores_list, fixed_size):
        return self.max_size

    def on_verified(self, n_tokens):
        self.context += n_tokens
        self.generated += n_tokens
        self.previous = n_tokens
        self.bypassed_cycles += self.skip
        record = (self.depth, 1 if self.skip else ACTIVE_BUDGET, n_tokens)
        self.history.append(record)
        if self.audit:
            self.verified_cycles.append(record)
