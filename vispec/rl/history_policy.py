"""History-based selection of a confidence threshold and verification budget."""

from collections import deque
import math

import numpy as np

from ..motivation.recorder import DraftHooks


MAX_DEPTH = 6
HISTORY_LEN = 3
ACTIONS = tuple((threshold, budget) for threshold in (0.05, 0.10, 0.20, 0.30)
                for budget in (10, 20, 30, 40))
MAX_BUDGET = max(budget for _, budget in ACTIONS)
LOG_THRESHOLDS = tuple(math.log(threshold) for threshold, _ in ACTIONS)
FEATURE_DIM = 4 + 3 * HISTORY_LEN


def cycle_features(context_len, n_img, generated, history):
    """Use only committed-token state and the last verified cycles, oldest first."""
    features = [min(context_len, 8192) / 4096.0,
                n_img / max(context_len, 1),
                min(generated, 512) / 512.0,
                len(history) / HISTORY_LEN]
    features.extend([0.0] * (3 * (HISTORY_LEN - len(history))))
    for depth, budget, tokens in history:
        features.extend((depth / MAX_DEPTH, budget / MAX_BUDGET, tokens / (MAX_DEPTH + 2)))
    return tuple(features)


class HistoryPolicy(DraftHooks):
    """Choose a preset once per tree, then apply its scalar depth threshold."""

    max_size = MAX_BUDGET - 1

    def __init__(self, *, weight=None, bias=None, fixed_action=None, audit=False):
        if fixed_action is not None:
            if weight is not None or bias is not None or not 0 <= fixed_action < len(ACTIONS):
                raise ValueError("Invalid fixed action")
        else:
            weight = np.asarray(weight, dtype=np.float32)
            bias = np.asarray(bias, dtype=np.float32)
            if (weight.shape != (len(ACTIONS), FEATURE_DIM) or bias.shape != (len(ACTIONS),)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                raise ValueError("Invalid history policy parameters")
        self.weight = weight
        self.bias = bias
        self.fixed_action = fixed_action
        self.audit = audit
        self.begin_episode(0, 0)

    def begin_episode(self, ctx_len, n_img):
        self.context_len = int(ctx_len)
        self.n_img = int(n_img)
        self.generated = 0
        self.history = deque(maxlen=HISTORY_LEN)
        self.verified_cycles = []
        self.verified_actions = []

    def on_draft_start(self):
        action = self.fixed_action
        if action is None:
            state = np.asarray(cycle_features(self.context_len, self.n_img, self.generated, self.history),
                               dtype=np.float32)
            action = int(np.argmax(self.weight @ state + self.bias))
        self.action = action
        self.log_threshold = LOG_THRESHOLDS[action]
        self.budget = ACTIONS[action][1]
        self.depth = 0

    def loop_depth(self, fixed_depth):
        return MAX_DEPTH

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self.depth = depth_done
        return depth_done < MAX_DEPTH and float(scores[0]) >= self.log_threshold

    def choose_size(self, scores_list, fixed_size):
        return self.budget - 1

    def on_verified(self, n_tokens):
        if self.fixed_action is not None and not self.audit:
            return
        self.context_len += n_tokens
        self.generated += n_tokens
        record = (self.depth, self.budget, n_tokens)
        self.history.append(record)
        if self.audit:
            self.verified_cycles.append(record)
            self.verified_actions.append(self.action)
