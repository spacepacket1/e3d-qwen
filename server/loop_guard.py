"""Abort degenerate repetition loops during generation.

Greedy decoding on the 7B scout adapter sometimes falls into a loop
("... REFLEXIVE_CROWDING + REFLEXIVE_CROWDING + REFLEXIVE_CROWDING ...") and
keeps going until the token cap: ~4 minutes of GPU per occurrence, and the
output is unparseable anyway. 2026-10-26 12:06-12:19: three consecutive scout
retries each burned ~260s this way and pushed the trading window into the maps
window. Since June, ~17% of all GPU time went into completions >= 12k chars.

The detector only fires on a unit of >= MIN_UNIT chars repeated back-to-back
across at least MIN_SPAN chars and MIN_REPEATS times, so ordinary JSON, tables
and short repeated tokens ("0,0,0") do not trip it.
"""
MIN_UNIT = 6
MAX_UNIT = 240
MIN_REPEATS = 8
MIN_SPAN = 200
CHECK_EVERY = 32       # segments (~tokens) between checks
TAIL_WINDOW = MAX_UNIT * MIN_REPEATS + 64


def detect_repetition_loop(text, min_unit=MIN_UNIT, max_unit=MAX_UNIT, min_repeats=MIN_REPEATS, min_span=MIN_SPAN):
    """Returns the repeating unit if `text` ends in a loop, else None."""
    tail = text[-TAIL_WINDOW:]
    for unit_len in range(min_unit, max_unit + 1):
        repeats = max(min_repeats, -(-min_span // unit_len))
        span = unit_len * repeats
        if len(tail) < span:
            break  # longer units need even more text
        unit = tail[-unit_len:]
        if len(set(unit)) < 3:
            continue  # whitespace runs, "======" rules and the like are not loops
        if tail.endswith(unit * repeats):
            return unit
    return None


def consume_with_loop_guard(stream, check_every=CHECK_EVERY):
    """Collects text from a stream of objects with a `.text` attribute (mlx_lm
    GenerationResponse). Stops early, closing the stream, when the output has
    degenerated into a loop. Returns (text, loop_unit_or_None, segments_seen)."""
    parts = []
    tail = ""
    n = 0
    try:
        for resp in stream:
            parts.append(resp.text)
            tail = (tail + resp.text)[-TAIL_WINDOW:]
            n += 1
            if n % check_every == 0:
                unit = detect_repetition_loop(tail)
                if unit is not None:
                    return "".join(parts), unit, n
        return "".join(parts), None, n
    finally:
        close = getattr(stream, "close", None)
        if close:
            close()
