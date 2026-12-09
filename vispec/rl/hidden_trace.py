"""Trace stage that also stores the target's hidden state at every position (input of hidden_ppo.py).

  CUDA_VISIBLE_DEVICES=4 python -m vispec.rl.hidden_trace --dataset coco_caption --run-name hidden --dmax 6

Same options and same files as `python -m vispec.motivation.run --stages trace`, with one more
array in every <out>/<dataset>/trace/<sample_id>.npz:

  hidden  [P, H] float16   hidden_states[0, -1] handed to topK_genrate when the tree at position p
                           was built: the target's state at the last committed token, from which
                           the root token of that tree (the target's next token) was computed.

No model file is changed. The state is read from the first argument of topK_genrate, at the
place where recorder.tracing already wraps that call, so the generation itself is the plain
trace pass (one target token per cycle, a full depth-dmax tree at every position).
"""

import sys
from contextlib import contextmanager

import numpy as np

from ..motivation import run as run_mod
from ..motivation import trace as trace_mod
from ..motivation.recorder import TraceRecorder, attached


class HiddenTraceRecorder(TraceRecorder):
    def begin_episode(self, ctx_len, n_img):
        super().begin_episode(ctx_len, n_img)
        self.hidden = []

    def take_hidden(self, hidden_states):
        if hidden_states.dim() != 3 or hidden_states.shape[0] != 1:
            raise RuntimeError(f"hidden_trace: unexpected hidden_states shape {tuple(hidden_states.shape)}")
        self.hidden.append(hidden_states[0, -1].detach().float().cpu().numpy().astype(np.float16))

    def episode(self):
        ep = super().episode()
        if len(self.hidden) != len(ep["roots"]):
            raise RuntimeError(f"hidden_trace: {len(self.hidden)} hidden states for {len(ep['roots'])} trees")
        ep["hidden"] = np.stack(self.hidden) if self.hidden else np.zeros((0, 0), np.float16)
        return ep


@contextmanager
def tracing_hidden(model, recorder):
    """recorder.tracing, plus the hidden state of every tree that was recorded."""
    layer = model.spec_layer
    original = layer.topK_genrate  # bound method of the class

    def traced(hidden_states, *args, **kwargs):
        out = recorder.capture(original(hidden_states, *args, **kwargs))
        recorder.take_hidden(hidden_states)  # only after the tree was stored, so the two lists stay aligned
        return out

    with attached(model, recorder):
        layer.topK_genrate = traced  # instance attribute shadows the method
        try:
            yield recorder
        finally:
            del layer.topK_genrate


def main():
    # run_trace looks these two names up in its module when it runs
    trace_mod.TraceRecorder = HiddenTraceRecorder
    trace_mod.tracing = tracing_hidden
    if not any(arg == "--stages" or arg.startswith("--stages=") for arg in sys.argv[1:]):
        sys.argv += ["--stages", "trace"]
    run_mod.main()


if __name__ == "__main__":
    main()
