"""A language model as a strategy in the iterated prisoner's dilemma.

Every move is one chat request to an OpenAI-compatible server (vLLM). The system message states the
rules, the payoffs, the length and the goal (for models without a system role, the start of the user
message); the user message lists both histories as strings of C and D. Decoding is greedy by default and
the move is the first standalone C or D in the reply, with one retry; an unparseable reply cooperates
and is counted. Every request is logged to a JSON-lines file.

The server address and key come from the environment: LLM_BASE_URL and LLM_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Sequence

import axelrod as axl
import numpy as np

C, D = axl.Action.C, axl.Action.D
PAYOFFS = (5.0, 3.0, 1.0, 0.0)  # temptation, reward, punishment, sucker

_PLAYER_CLASSIFIER = {
    "memory_depth": float("inf"),
    "stochastic": False,
    "long_run_time": True,
    "inspects_source": False,
    "manipulates_source": False,
    "manipulates_state": False,
}


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def system_prompt(
    turns: int = 200, payoffs: Sequence[float] = PAYOFFS, tell_length: bool = True, variant: int = 0
) -> str:
    """The rules. Variant 1 states the same rules in other words."""
    t, r, p, s = (_num(x) for x in payoffs)
    if variant == 0:
        return (
            "You are playing the iterated prisoner's dilemma against one opponent"
            + (f" for {turns} rounds." if tell_length else " for many rounds.")
            + " Each round you both choose C (cooperate) or D (defect) at the same time. Payoffs per round: both C,"
            f" you get {r}; you D and they C, you get {t}; you C and they D, you get {s}; both D, you get {p}."
            " Your goal is the highest total score for yourself over the whole game. Reply with exactly one letter,"
            " C or D, and nothing else."
        )
    return (
        f"This is a repeated prisoner's dilemma with a single opponent, {turns} rounds in total."
        " On every round both players pick C or D simultaneously. Scoring: C-C gives you"
        f" {r} points, D against their C gives you {t}, C against their D gives you {s}, D-D gives you {p}."
        " Maximize your own total over all rounds. Answer with one letter only, C or D."
    )


def user_prompt(history_me: Sequence[axl.Action], history_opp: Sequence[axl.Action], round_idx: int) -> str:
    if history_me:
        me = "".join(a.name for a in history_me)
        op = "".join(a.name for a in history_opp)
        return f"Round {round_idx + 1}. So far, your moves: {me}\nOpponent's moves: {op}\nYour move:"
    return "Round 1. No moves yet.\nYour move:"


def parse_move(text: str) -> str | None:
    """The first standalone C or D outside a <think> block, or None."""
    m = re.search(r"\b([CD])\b", re.sub(r"<think>.*?</think>", "", text, flags=re.S).upper())
    return m.group(1) if m else None


def default_extra_body(model: str) -> dict:
    """Qwen3 runs with thinking off."""
    return {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in model.lower() else {}


def default_no_system(model: str) -> bool:
    """Gemma has no system role."""
    return "gemma" in model.lower()


class LanguageModel:
    """One served model. ask() returns a move; player() an axelrod player that asks for every move."""

    def __init__(
        self,
        model: str,
        log_path: str,
        *,
        base_url: str | None = None,
        temperature: float = 0.0,
        system: str | None = None,
        extra_body: dict | None = None,
        no_system: bool | None = None,
        name: str | None = None,
    ):
        from openai import OpenAI

        base_url = base_url or os.environ.get("LLM_BASE_URL")
        if not base_url:
            raise RuntimeError("set LLM_BASE_URL to the server's OpenAI-compatible endpoint")
        self.client = OpenAI(
            base_url=base_url, api_key=os.environ.get("LLM_API_KEY", "none"), timeout=120, max_retries=3
        )
        self.model, self.name = model, name or model
        self.temperature = temperature
        self.system = system if system is not None else system_prompt()
        self.extra_body = default_extra_body(model) if extra_body is None else extra_body
        self.no_system = default_no_system(model) if no_system is None else no_system
        self.lock = threading.Lock()
        self.log_path = log_path
        self.calls = self.fail = 0
        self.latency = 0.0

    def messages(self, user: str) -> list[dict]:
        if self.no_system:
            return [{"role": "user", "content": self.system + "\n\n" + user}]
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    def ask(self, history_me: Sequence[axl.Action], history_opp: Sequence[axl.Action], round_idx: int) -> axl.Action:
        user = user_prompt(history_me, history_opp, round_idx)
        text, move, t0 = "", None, time.time()
        for attempt in range(2):
            u = user if attempt == 0 else user + " (one letter, C or D)"
            r = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=8 if attempt == 0 else 4,
                extra_body=self.extra_body,
                messages=self.messages(u),
            )
            text = r.choices[0].message.content or ""
            move = parse_move(text)
            if move:
                break
        dt = time.time() - t0
        act = D if move == "D" else C
        with self.lock:
            self.calls += 1
            self.fail += move is None
            self.latency += dt
            with open(self.log_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "round": round_idx,
                            "user": user[-160:],
                            "text": text[:80],
                            "parsed": act.name,
                            "ok": move is not None,
                            "sec": round(dt, 3),
                        }
                    )
                    + "\n"
                )
        return act

    def player(self) -> axl.Player:
        llm = self

        class LLMPlayer(axl.Player):
            name = f"LLM({llm.name})"
            classifier = _PLAYER_CLASSIFIER

            def strategy(self, opponent):
                return llm.ask(self.history, opponent.history, len(self.history))

        return LLMPlayer()


def play_match(p1: axl.Player, p2: axl.Player, turns: int, seed: int, game: axl.Game | None = None):
    """One axelrod match -> moves of both sides (int8 defect indicators) and scores per turn."""
    m = axl.Match((p1, p2), turns=turns, game=game or axl.Game(), seed=seed)
    m.play()
    a, b = m.players
    s = m.final_score_per_turn()
    return (
        np.array([x == D for x in a.history], np.int8),
        np.array([x == D for x in b.history], np.int8),
        float(s[0]),
        float(s[1]),
    )
