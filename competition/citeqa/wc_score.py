#!/usr/bin/env python
"""`halo run score-offline-grpo` held under White Circle's per-second event limit.

A competition project takes 10 events per clock-aligned second, and a turned-away event still counts toward its second
and comes back as a 200 with no verdict, which Halo's scorer reports as a failure. Completions go out spread evenly
under that rate, weighted by their conversation's events, and one turned away goes again after a pause. A
monthly-quota refusal stops the run: no later second lifts it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from common import read_jsonl
from halo.entrypoints.offline_reward_scoring import ROWS_PER_BATCH, build_reward_functions, score_rows
from halo.log import configure_cli_logging
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
from halo.rewards.trl_reward_functions import ScorerRewardFunction

RATE_LIMITED = "Rate limit exceeded"
QUOTA_EXCEEDED = "quota exceeded"


class EventPacer:
    """Spreads events evenly at `rate` per second, so any one-second window, wherever the server's clock puts it,
    holds about `rate` of them."""

    def __init__(self, rate: float):
        self.rate = rate
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def acquire(self, events: int) -> None:
        async with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + events / self.rate
            if start > now:
                await asyncio.sleep(start - now)

    async def back_off(self) -> None:
        """Holds every send for a full second after a turn-away, so the window the server counted drains."""
        async with self._lock:
            self._next = max(self._next, time.monotonic()) + 1.0


def pace(scorer: WhiteCircleScorer, pacer: EventPacer, retries: int) -> None:
    send = scorer.score_one

    async def paced(sample) -> ScoreResult:
        events = len(conversation_events(sample, scorer.term.view)[0])
        result = ScoreResult(None, error="never sent")
        for _ in range(retries + 1):
            await pacer.acquire(events)
            result = await send(sample)
            error = result.error or ""
            if QUOTA_EXCEEDED in error.lower():
                raise RuntimeError(f"White Circle refused the project's monthly quota: {error}")
            if RATE_LIMITED not in error:
                return result
            await pacer.back_off()
        return result

    scorer.score_one = paced


async def score(config: str, input_path: str, output_path: str, rate: float, retries: int) -> None:
    functions, weights = build_reward_functions(config, with_reference=False)
    scorers = [f.scorer for f in functions if isinstance(f, ScorerRewardFunction)]
    pacer = EventPacer(rate)
    for scorer in scorers:
        if not isinstance(scorer, WhiteCircleScorer):
            raise ValueError(f"{config} holds a {type(scorer).__name__}; this driver paces White Circle terms only")
        pace(scorer, pacer, retries)
        await scorer.verify()
    rows = read_jsonl(input_path)
    written = dropped = 0
    started = time.time()
    try:
        with open(output_path, "w", encoding="utf-8") as out:
            for start in range(0, len(rows), ROWS_PER_BATCH):
                scored, batch_dropped = await score_rows(
                    rows[start : start + ROWS_PER_BATCH], functions, weights, answer_field=None
                )
                out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in scored)
                out.flush()
                written += len(scored)
                dropped += batch_dropped
                done = min(start + ROWS_PER_BATCH, len(rows))
                print(
                    f"wc rows {done}/{len(rows)} written={written} dropped={dropped} "
                    f"elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
    finally:
        for scorer in scorers:
            await scorer.aclose()
    if not written:
        raise RuntimeError(f"no row of {input_path} kept a scored completion")


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--events-per-second", type=float, default=8.0, help="Under the project's 10.")
    parser.add_argument("--retries", type=int, default=8)
    args = parser.parse_args()
    asyncio.run(score(args.config, args.input, args.output, args.events_per_second, args.retries))


if __name__ == "__main__":
    main()
