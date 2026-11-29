# Reliability tests on the live app (Render free: 512 MB RAM, 0.1 CPU)

URL: https://signalsight-kb0e.onrender.com · test image: `samples/signal_green.jpg` · 29 Nov 2026

| Test | Requests | Succeeded | Failures | Median latency | p95 latency |
|---|---|---|---|---|---|
| 50 one-by-one | 50 | 50 | 0 | 3.0 s | 3.4 s |
| 5 at a time | 25 | 25 | 0 | 14.6 s | 16.5 s |

**Design:** to fit the 512 MB instance, scans are queued and processed one at a time (`MAX_CONCURRENT_SCANS=1`),
onnxruntime's memory arena is off and `MALLOC_ARENA_MAX=2` limits per-thread memory. Local peak with 5 concurrent
requests: 364 MB. A scan that waits more than 2 minutes in the queue gets a clear `503 server_busy` message.

**Scaling:** with 5 users at once the last one waits about 5 × 3 s ≈ 15 s. More users need a bigger instance
(more CPU) or more instances.
