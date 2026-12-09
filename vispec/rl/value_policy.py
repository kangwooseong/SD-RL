"""Joint budget selection after the first common draft expansion."""

import math

import numpy as np

from .history_policy import ACTIONS, FEATURE_DIM as HISTORY_FEATURE_DIM, LOG_THRESHOLDS, MAX_DEPTH, HistoryPolicy, cycle_features


ANCHOR_ACTION = ACTIONS.index((0.10, 20))
FEATURE_DIM = HISTORY_FEATURE_DIM + 4


def value_features(context_len, n_img, generated, history, scores):
    """Combine past verification outcomes with the current frontier's top scores."""
    best, second, third, fourth = scores
    return cycle_features(context_len, n_img, generated, history) + (
        max(-16.0, min(0.0, best)) / 4.0,
        min(best - second, 8.0) / 4.0,
        min(best - third, 8.0) / 4.0,
        min(best - fourth, 8.0) / 4.0,
    )


def select_action(features, w1, b1, w2, b2, margin):
    state = np.asarray(features, dtype=np.float32)
    values = w2 @ np.maximum(w1 @ state + b1, 0) + b2
    # Predict the savings over the confidence rule. Its true relative value is zero.
    values[ANCHOR_ACTION] = 0.0
    action = int(np.argmax(values))
    return action if values[action] > margin else ANCHOR_ACTION


class ValuePolicy(HistoryPolicy):
    """Apply one small CPU value network per cycle and reuse the confidence loop."""

    def __init__(self, *, w1=None, b1=None, w2=None, b2=None, margin=0.0, fixed_action=None, audit=False):
        initial = ANCHOR_ACTION if fixed_action is None else fixed_action
        super().__init__(fixed_action=initial, audit=audit)
        self.initial_action = initial
        if fixed_action is not None:
            if any(array is not None for array in (w1, b1, w2, b2)):
                raise ValueError("Choose a fixed action or a value model")
            return

        self.fixed_action = None
        self.w1, self.b1, self.w2, self.b2 = (np.asarray(a, dtype=np.float32) for a in (w1, b1, w2, b2))
        hidden = self.b1.size
        if (hidden < 1 or self.w1.shape != (hidden, FEATURE_DIM) or self.b1.shape != (hidden,)
                or self.w2.shape != (len(ACTIONS), hidden) or self.b2.shape != (len(ACTIONS),)
                or not all(np.isfinite(a).all() for a in (self.w1, self.b1, self.w2, self.b2))
                or not math.isfinite(margin) or margin < 0):
            raise ValueError("Invalid value policy parameters")
        self.margin = float(margin)

    def _set_action(self, action):
        self.action = action
        self.log_threshold = LOG_THRESHOLDS[action]
        self.budget = ACTIONS[action][1]

    def on_draft_start(self):
        self._set_action(self.initial_action)
        self.depth = 0

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self.depth = depth_done
        if depth_done >= MAX_DEPTH:
            return False
        if depth_done == 1 and self.fixed_action is None:
            frontier = scores[:4].tolist()
            features = value_features(self.context_len, self.n_img, self.generated, self.history, frontier)
            self._set_action(select_action(features, self.w1, self.b1, self.w2, self.b2, self.margin))
            return frontier[0] >= self.log_threshold
        return float(scores[0]) >= self.log_threshold
