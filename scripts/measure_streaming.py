#!/usr/bin/env python3
"""Headless streaming-smoothness verdict.

Replays a captured trace (same burst timing) through the real :class:`StreamUI`
headless seam (``step_frame`` = one bounded reveal + explicit frame flush),
sampling the composed frame's visible length every ~4ms, then reporting how
much visible text grows per frame and printing a SMOOTH / CHOPPY verdict.

Usage: uv run python scripts/measure_streaming.py <trace.jsonl>
Exit code is always 0 (the verdict is informational); deterministic, no network.
"""

from __future__ import annotations

import argparse
import io
import time

from rich.console import Console

from uzoocode.agent.agent import Agent
from uzoocode.ai.models import Models
from uzoocode.ai.replay import ReplayProvider, read_trace
from uzoocode.tools import create_coding_registry
from uzoocode.tools.search import build_search_provider
from uzoocode.tui.stream_ui import StreamUI

_CHARS_SUDDEN = 64


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int((len(sorted_vals) - 1) * p)
    return sorted_vals[idx]


def report(prefix: str, samples: list[tuple[float, int]]) -> None:
    growth = [b - a for (_, a), (_, b) in zip(samples, samples[1:]) if b > a]
    print(f"[{prefix}] frames(samples): {len(samples)}")
    if not growth:
        print(f"[{prefix}] no positive growth recorded")
        return
    print(f"[{prefix}] first ~30 grows (A -> +N):")
    for i, g in enumerate(growth[:30]):
        print(f"  {prefix} {i}: +{g}")
    n = len(growth)
    growth_sorted = sorted(growth)
    mean = sum(growth) / n
    median = percentile(growth_sorted, 0.5)
    p90 = percentile(growth_sorted, 0.90)
    mx = growth_sorted[-1]
    sudden = sum(1 for g in growth if g > _CHARS_SUDDEN)
    print(
        f"[{prefix}] chars-per-frame: mean={mean:.1f} median={median:.0f} "
        f"p90={p90:.0f} max={mx:.0f}  sudden(>{_CHARS_SUDDEN})={sudden}"
    )


def run(trace_path: str) -> int:
    rows = read_trace(trace_path)
    if not rows:
        print("error: empty trace", file=__import__("sys").stderr)
        return 1
    trace_duration = float(rows[-1]["t"])
    provider = ReplayProvider(rows)
    models = Models(provider, default_model="measure")
    agent_factory = lambda: Agent(
        models,
        create_coding_registry(".", search=build_search_provider({})),
        system_prompt="",
    )

    ui = StreamUI(agent_factory)
    # Headless: suppress step_frame's frame writes (we record lengths ourselves).
    ui._console = Console(file=io.StringIO())

    ui.submit("measure")
    samples: list[tuple[float, int]] = []
    started = time.monotonic()
    deadline = started + trace_duration + 8.0
    while time.monotonic() < deadline:
        ui.step_frame()
        samples.append((time.monotonic(), len(ui.render_frame_text())))
        settled = not ui._busy and not (ui._pending_t or ui._pending_a)
        if settled and time.monotonic() - started > 1.0:
            break
        time.sleep(0.004)

    report("measure", samples)
    growth = [b - a for (_, a), (_, b) in zip(samples, samples[1:]) if b > a]
    if not growth:
        verdict = "SMOOTH"
    else:
        gs = sorted(growth)
        p90 = percentile(gs, 0.90)
        mx = gs[-1]
        verdict = "SMOOTH" if p90 <= 40 and mx <= 120 else "CHOPPY"
    print(f"VERDICT: {verdict}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure streaming smoothness of a trace")
    parser.add_argument("trace", help="JSONL trace produced by capture/synth")
    args = parser.parse_args(argv)
    return run(args.trace)


if __name__ == "__main__":
    raise SystemExit(main())
