# Reliability tests on the live app (Render free: 512 MB RAM, 0.1 CPU)

URL: https://signalsight-kb0e.onrender.com · test image: `samples/signal_green.jpg` · 29 Nov 2026

| Run | Test | Requests | Succeeded | Failures | Median latency | p95 latency |
|---|---|---|---|---|---|---|
| 1 (before fix) | 50 one-by-one | 50 | 50 | 0 | 2.6 s | 2.8 s |
| 1 (before fix) | 5 at a time | 25 | 0 | 25 (HTTP 502) | – | – |
| 2 (after fix) | 50 one-by-one | 50 | 50 | 0 | 3.0 s | 3.4 s |
| 2 (after fix) | 5 at a time | 25 | 25 | 0 | 14.6 s | 16.5 s |

**Cause of run-1 failures:** 5 scans processed in parallel used about 640 MB (measured locally),
above Render's 512 MB limit, so the server crashed and restarted (HTTP 502).

**Fix:** scans are queued and processed one at a time (`MAX_CONCURRENT_SCANS=1`), onnxruntime's memory
arena is off and `MALLOC_ARENA_MAX=2` limits per-thread memory. Local peak with 5 concurrent requests: 364 MB.
A scan that waits more than 2 minutes in the queue gets a clear `503 server_busy` message instead of a crash.

**Trade-off:** under load, requests wait in line, so with 5 users at once the last one waits about
5 × 3 s ≈ 15 s (median 14.6 s above). More users need a bigger instance (more CPU) or more instances.
