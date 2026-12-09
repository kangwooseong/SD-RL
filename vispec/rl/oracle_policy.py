"""Shared causal observations and a lightweight depth policy for trace-trained PPO."""

import math

from ..motivation.recorder import DraftHooks


MAX_DEPTH = 6
CANDIDATE_BUDGET = 20  # ViSpec convention includes the root token.
DEPTH_FEATURE_DIM = 5


def depth_features(depth, best, runner_up, previous_best, context_len):
    """Scores are cumulative log probabilities from the just-expanded level."""
    drop = 0.0 if previous_best is None else previous_best - best
    return (
        depth / MAX_DEPTH,
        max(-16.0, min(best, 0.0)) / 4.0,
        max(0.0, min(best - runner_up, 8.0)) / 4.0,
        max(0.0, min(drop, 8.0)) / 4.0,
        min(context_len, 8192) / 4096.0,
    )


class DepthPolicy(DraftHooks):
    """Apply an exported PPO logit or a cumulative-confidence threshold in ViSpec."""

    max_size = CANDIDATE_BUDGET - 1

    def __init__(self, *, weights=None, bias=0.0, threshold=None, audit=False):
        if (weights is None) == (threshold is None):
            raise ValueError("Provide either PPO weights or a confidence threshold")
        if weights is not None:
            self.weights = tuple(float(weight) for weight in weights)
            self.bias = float(bias)
            if len(self.weights) != DEPTH_FEATURE_DIM or not all(
                math.isfinite(value) for value in (*self.weights, self.bias)
            ):
                raise ValueError("Invalid depth policy weights")
        if threshold is not None and not 0 < threshold <= 1:
            raise ValueError("Confidence threshold must be in (0, 1]")
        self.log_threshold = None if threshold is None else math.log(threshold)
        self.audit = audit
        self.begin_episode(0, 0)

    def begin_episode(self, ctx_len, n_img):
        self.context_len = int(ctx_len)
        self.verified_depths = []
        self.on_draft_start()

    def on_draft_start(self):
        self.previous_best = None
        self.draft_depth = 0

    def loop_depth(self, fixed_depth):
        return MAX_DEPTH

    def continue_drafting(self, depth_done, scores, topk_p, last_p):
        self.draft_depth = depth_done
        if depth_done >= MAX_DEPTH:
            return False
        if self.log_threshold is not None:
            return float(scores[0]) >= self.log_threshold

        best, runner_up = scores[:2].tolist()
        features = depth_features(depth_done, best, runner_up, self.previous_best, self.context_len)
        self.previous_best = best
        return self.bias + sum(weight * value for weight, value in zip(self.weights, features)) > 0

    def choose_size(self, scores_list, fixed_size):
        return self.max_size

    def on_verified(self, n_tokens):
        self.context_len += n_tokens
        if self.audit:
            self.verified_depths.append(self.draft_depth)
