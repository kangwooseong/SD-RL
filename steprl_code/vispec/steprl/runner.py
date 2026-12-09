"""One question = one episode: S drafts a step, a decider chooses what to do with it.

Actions
  ACCEPT   keep S's step without asking L
  CHECK    L scores the step (0-9); keep it if score >= tau, otherwise L rewrites it
  REWRITE  L writes the step
  L_REST   L writes everything that is left in one call (only the question-level router uses it)

The time of an episode is the wall-clock time of the whole loop (image preprocessing,
every model call and the decider itself). L never touches the question unless an action
needs it, so an episode that only accepts pays nothing for L.
"""

import time
from dataclasses import dataclass

from .data import score as score_answer
from .steps import TYPES, has_digit, has_unit, is_final, step_type

ACCEPT, CHECK, REWRITE, L_REST = 0, 1, 2, 3
ACTION_NAMES = ("accept", "check", "rewrite", "l_rest")
N_POLICY_ACTIONS = 3  # the learned policy chooses among ACCEPT / CHECK / REWRITE

FEAT_NAMES = (
    "step_index",
    "type_read",
    "type_arith",
    "type_conclude",
    "type_other",
    "s_mean_logprob",
    "s_min_logprob",
    "n_tokens",
    "has_digit",
    "has_unit",
    "frac_accepted",
    "frac_checked",
    "frac_l_written",
    "has_prev_score",
    "last_score",
    "mean_score",
)
FEAT_DIM = len(FEAT_NAMES)


@dataclass
class EpisodeCfg:
    max_steps: int = 12
    max_step_tokens: int = 96
    max_total_tokens: int = 512
    tau: float = 7.0  # CHECK keeps the step when the L score is at least this


class EpState:
    """What happened earlier in the episode (inputs for the features)."""

    def __init__(self):
        self.n_steps = 0
        self.n_accept = self.n_check = self.n_l_written = 0
        self.scores = []

    def add(self, action, by_l, score):
        self.n_steps += 1
        self.n_accept += action == ACCEPT
        self.n_check += action == CHECK
        self.n_l_written += bool(by_l)
        if score is not None:
            self.scores.append(score)


def features(draft, st):
    """State vector for S's draft step. The L score of *this* step is not in it: asking for
    that score is itself one of the actions."""
    kind = step_type(draft.text)
    lp = draft.logprobs or [0.0]
    n = max(st.n_steps, 1)
    return [
        min(st.n_steps / 10.0, 1.5),
        *[float(kind == t) for t in TYPES],
        max(sum(lp) / len(lp), -5.0),
        max(min(lp), -10.0) / 5.0,
        min(len(draft.ids) / 50.0, 2.0),
        float(has_digit(draft.text)),
        float(has_unit(draft.text)),
        st.n_accept / n,
        st.n_check / n,
        st.n_l_written / n,
        float(bool(st.scores)),
        st.scores[-1] / 9.0 if st.scores else 0.0,
        sum(st.scores) / len(st.scores) / 9.0 if st.scores else 0.0,
    ]


def _sync_time(model):
    return model._sync()


def _finish(item, method, text, t0, model_for_sync, models, steps):
    wall = _sync_time(model_for_sync) - t0
    correct, pred = score_answer(item, text)
    calls = [c for m in models for c in m.calls]
    return {
        "id": item.id,
        "dataset": item.dataset,
        "method": method,
        "correct": bool(correct),
        "pred": pred,
        "no_answer": pred is None,
        "wall": wall,
        "text": text,
        "steps": steps,
        "calls": calls,
        "l_new": sum(c["new"] for c in calls if c["m"] == "L" and c["kind"] != "score"),
        "s_new": sum(c["new"] for c in calls if c["m"] == "S"),
    }


def run_single(model, item, cfg, method):
    """The whole answer from one model in one generate call (S-only / L-only)."""
    image = item.image
    t0 = _sync_time(model)
    model.start(image, item.prompt)
    out = model.generate_rest(cfg.max_total_tokens)
    return _finish(item, method, out.text, t0, model, [model], [])


def run_episode(S, L, item, decider, cfg):
    image = item.image
    t0 = _sync_time(S)
    S.start(image, item.prompt)
    L.start(image, item.prompt)
    decider.reset(item)
    st = EpState()
    text, steps, blanks, used = "", [], 0, 0

    while len(steps) < cfg.max_steps and used < cfg.max_total_tokens:
        draft = S.draft_step(cfg.max_step_tokens)
        if not draft.text.strip():  # empty line, or the model stopped without writing anything
            blanks += 1
            if draft.eos or blanks > 3:
                break
            S.commit(draft.ids)
            L.append_text(draft.text)
            text += draft.text
            continue

        feat = features(draft, st)
        t_dec = time.perf_counter()
        action, tau = decider.act(feat, draft, st)
        t_dec = time.perf_counter() - t_dec
        rec = {
            "i": len(steps),
            "type": step_type(draft.text),
            "action": ACTION_NAMES[action],
            "s_text": draft.text,
            "feat": [round(x, 4) for x in feat],
            "score": None,
            "by": "S",
            "t_decide": t_dec,
        }

        if action == L_REST:
            rest = L.generate_rest(max(cfg.max_total_tokens - used, 16))
            rec.update(by="L", text=rest.text)
            steps.append(rec)
            text += rest.text
            break

        adopted, writer, other = draft, S, L
        if action == CHECK:
            rec["score"] = L.score(draft.text)
            if rec["score"] < tau:
                action_done = REWRITE
            else:
                action_done = ACCEPT
        else:
            action_done = action
        if action_done == REWRITE:
            adopted, writer, other = L.draft_step(cfg.max_step_tokens), L, S
            rec["by"] = "L"

        step_text = adopted.text
        writer.commit(adopted.ids)
        if not adopted.eos and not step_text.endswith("\n"):  # cut off by the token limit
            writer.append_text("\n")
            step_text += "\n"
        other.append_text(step_text)
        text += step_text
        used += len(adopted.ids)
        rec["text"] = step_text
        steps.append(rec)
        st.add(action, rec["by"] == "L", rec["score"])
        if adopted.eos or is_final(step_text):
            break

    return _finish(item, decider.name, text, t0, S, [S, L], steps)
