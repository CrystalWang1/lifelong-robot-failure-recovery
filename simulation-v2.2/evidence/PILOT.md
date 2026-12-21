# Reported Windows V2.2 pilot (27 matched simulation missions)

User-provided verifier output: nine scene seeds, each repeated across three
conditions, six training and three test seeds per arm. This is a small pilot,
not an independent re-audit.

| Metric | A Local only | B LLM frozen | C LLM continual |
|---|---:|---:|---:|
| All mission successes | 7/9 | 7/9 | 7/9 |
| Training successes | 5/6 | 5/6 | 5/6 |
| Test successes | 2/3 | 2/3 | 2/3 |
| Collisions | 0 | 0 | 0 |
| LLM calls, all | 0 | 10 | 7 |
| LLM calls, test | 0 | 3 | 1 |
| Mean test wall time (s) | 18.9003 | 114.0063 | 41.601 |

The continual model-enabled condition made 66.7% fewer test calls and had
63.5% lower mean test wall time than the frozen model-enabled condition.
Mission success was identical across conditions; local-only was faster.
Four records were promoted, representing three unique paths and all three
families. Origins: diagnostic (2), LLM+diagnostic (1), LLM (1).

The LLM-attributed perception composite at training seed 2300504 was outside
the local candidate pool for that source case: REDOCK_BASE, REACQUIRE_BURST,
REPLAN_ARM, RETRY_GRASP_YAW_ALIGNED. The local condition also succeeded with
a different path. No outside-source-local-pool record was successfully reused
in the held-out test. One diagnostic-origin dock record was successfully
reused across held-out seeds. The held-out perception mission failed in all
arms. These results illustrate bounded discovery and optional consultation,
not a statistically established benefit or universal recovery ability.

A separate previously reported V2.1 pilot had 18 missions, 6/9 successful
per arm, zero collisions and zero LLM calls, with three distinct locally
synthesized composites and two cross-seed reuses.

No raw run records are bundled. Preserve the local raw experiment directories
separately for future research replication and verification.

SHA-256 of supplied V2.2 console log: 4a1d216bf9f11fe5b07fe84301f12ff3cd46e086b64123eba5c573e416ed0177
