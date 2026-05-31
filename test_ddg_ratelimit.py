"""Probe DuckDuckGo rate limits by making calls at progressively shorter intervals.

Runs N calls in sequence, with the inter-call delay decreasing from START_DELAY to
STOP_DELAY in equal steps. Reports status, result count, and wall time for each call.
Stops immediately on RatelimitException and reports the threshold.
"""

import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

try:
    from duckduckgo_search.exceptions import RatelimitException
except ImportError:
    RatelimitException = None

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

# Representative queries — same variety as the pipeline uses
_QUERIES = [
    '"高雄佛教堂" "temple"',
    '"高雄佛教堂" "Kaohsiung"',
    '"鳳山佛教蓮社" "Buddhist"',
    '"煮雲法師" "monk"',
    '"苓雅區" "Kaohsiung"',
    '"高雄佛教堂" "Kaohsiung Temple"',
    '"鳳山佛教蓮社" "Lotus Society"',
    '"宜蘭" "Buddhist"',
]

START_DELAY = 2.0   # seconds — starting interval between calls
STOP_DELAY  = 0.1   # seconds — ending interval
TOTAL_CALLS = 24    # total calls; delay decreases linearly across them


def probe():
    n = TOTAL_CALLS
    delays = [START_DELAY - (START_DELAY - STOP_DELAY) * i / (n - 1) for i in range(n)]

    print(f"DDG rate-limit probe: {n} calls, delay {START_DELAY:.1f}s → {STOP_DELAY:.1f}s\n")
    print(f"  {'#':>3}  {'delay':>7}  {'status':>12}  {'results':>8}  {'wall':>7}  query")
    print("  " + "─" * 72)

    for i, delay in enumerate(delays):
        query = _QUERIES[i % len(_QUERIES)]
        t0 = time.time()
        status = "OK"
        n_results = 0
        error_msg = ""

        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))
            n_results = len(results)
            if n_results == 0:
                status = "EMPTY"
        except Exception as e:
            elapsed = time.time() - t0
            is_rl = RatelimitException and isinstance(e, RatelimitException)
            status = "RATELIMIT" if is_rl else "ERROR"
            error_msg = str(e)[:60]
            print(
                f"  {i+1:>3}  {delay:>6.2f}s  {status:>12}  {'—':>8}  "
                f"{elapsed:>5.2f}s  {query[:40]}"
            )
            if error_msg:
                print(f"       ↳ {error_msg}")
            if is_rl:
                print(f"\n⚠  Rate limit triggered at call #{i+1}, delay={delay:.2f}s")
                print(f"   Calls completed without issue: {i}")
                print(f"   Recommendation: keep inter-call delay > {delays[max(0,i-1)]:.2f}s")
            return

        elapsed = time.time() - t0
        print(
            f"  {i+1:>3}  {delay:>6.2f}s  {status:>12}  {n_results:>8}  "
            f"{elapsed:>5.2f}s  {query[:40]}"
        )

        if i < len(delays) - 1:
            time.sleep(delay)

    print(f"\n✓  All {n} calls completed without rate limiting.")
    print(f"   Minimum delay tested: {STOP_DELAY:.2f}s — DDG did not throttle at this rate.")


if __name__ == "__main__":
    probe()
