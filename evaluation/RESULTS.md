# Test results

## Latency

URL: https://signalsight-kb0e.onrender.com · model: real

| Request | Median (ms) | p95 (ms) |
|---|---|---|
| image | 3101 | 3805 |
| clip | 15004 | 16897 |

Cold start (recorded separately): /health 127 ms, first image 4151 ms.

## Reliability

| Test | Requests | Failures | Success rate | Status codes |
|---|---|---|---|---|
| sequential | 50 | 0 | 100.0% | {'200': 50} |
| concurrent_5 | 25 | 0 | 100.0% | {'200': 25} |
