# Step 50B.5D.6C.3 — Native recovery synthetic lifecycle validation

Additive research test package for the unchanged Phase 2B observer. Source
archive SHA256: f47f5b429091e97e649b2485a81dcfeb10ca7693e9f50575a8285f346b5819fe.
The three Phase 2B modules and original profile are byte-pinned. No factory
process, launch file, profile, robot driver, motion publisher, or controller
interface is modified, started, stopped or invoked by this package.

## Isolation
Run only in the existing Ubuntu ROS Humble container after the stationary
robot and empty domain-73 discovery check. The runner requires exact
ROS_DOMAIN_ID=73, ROS_LOCALHOST_ONLY=1 and rmw_fastrtps_cpp before importing
ROS; refuses known alternate discovery/profile environment settings and local
default XML profiles. The test profile uses dedicated /mlcarp_s50c names,
not production names. No real Nav2 stack or hardware simulation is started.
Dummy infrastructure nodes have no actuator connections. Actual
NavigateToPose and NavigateThroughPoses ROS ActionServers and ActionClients
communicate exclusively on the two fixed synthetic action names. Goal
payloads are empty and disregarded by the fixture. The synthetic callbacks
only publish feedback/status and produce synthetic action results. The BT
fixture publishes a synthetic BehaviorTreeLog on the dedicated namespace.

Every case starts a new owned POSIX process group and separate observer
process. Before any server is created, five seconds of discovery must show
only the fixture guard node and permitted ROS infrastructure. During
runtime unexpected graph nodes, topics or services abort the run. These are
defense-in-depth checks, not authentication or a physical hardware safety
guarantee. Do not run on an occupied test domain. No root privileges or
vendor restart are needed. The runner terminates only owned fixture groups
on failure/interrupt; SIGSTOP/CONT in S17 apply only to the child observer.
The fixture closes its own action clients, servers, nodes and executor.
A power loss or SIGKILL cannot guarantee cleanup; verify the domain is
empty afterward, and do not use broad process-kill commands.

## Scenarios
| Case | Test | Required evidence |
| --- | --- | --- |
| S01 | Missing infrastructure | Incomplete graph, always UNKNOWN |
| S02 | Healthy graph, no nav | Stable, both absent, INACTIVE |
| S03 | Both servers idle | Both present, no goal, UNKNOWN or explicit INACTIVE |
| S04 | Active goal | Matching UUID, EXECUTING |
| S05 | Recovery attempt increments | Observed increase 3, no recovery claim |
| S06 | BT event | Synthetic event, goal attribution unavailable |
| S07 | Succeed | Active-to-success with same UUID |
| S08 | Abort | Active-to-unsuccessful with same UUID |
| S09 | Retained abort | Abort before observer startup, actual terminal wire traffic after stabilization, no locally attributed abort |
| S10 | Canceling | Accepted cancellation, matching CANCELING observation |
| S11 | Canceled | Matching canceling and terminal CANCELED |
| S12 | Concurrent goals | Both UUIDs executing, aggregate UNKNOWN |
| S13 | Duplicate servers | Two independent status publisher owners, stable ambiguous graph, UNKNOWN |
| S14 | Restart | Active predecessor, old fixture goal completed, server recreated, new endpoint identity and graph epoch, history absent |
| S15 | Stale feedback | Active goal still present, receipt time exceeds freshness, UNKNOWN |
| S16 | Counter regresses | Specific conflict, UNKNOWN |
| S17 | Observer interruption | Child only paused 3.5 s, graph gap and epoch reset, UNKNOWN |
| S18 | Terminal status repeated | Same original terminal timestamp, wire repetitions, expires despite repetitions |

S14 intentionally completes the old fixture goal before destroying the
server; it tests epoch/identity invalidation, not a crash with a live goal.
S09 and S18 use the Humble private ActionServer._handle.publish_status()
method to republish from the *same* actual server publisher rather than
injecting a duplicate publisher. It is guarded by a capability check and
requires on-device verification. Independent wire tap evidence shows the
same terminal messages on the synthetic status channel; it does not prove
each observer callback received every DDS message. The observer is unchanged
and does not record raw status reception for historical goals.

## Evidence
Each case writes raw observer rows and summary, fixture stimulus JSONL
(including action result codes, UUIDs, independent status wire tap, graph
ambiguity evidence), fixture/observer stdout, cleanup result. The offline
verifier rereads them and checks scenario-specific predicates, hashes every
evidence file, and requires all authority flags disabled. It does not use
the fixture's own claim of success as the sole criterion. These are local
consistency/integrity checks, not authenticated hardware provenance. The
cohort stops on the first fixture or evidence failure. Partial cohorts are
not promoted as full verification. Output directories are exclusive; use a
new directory for any retry.

## Installation and execution
From Windows hardware-v3.0, extract into a temporary directory and copy new
files only. Run:
    py -3.12 -m unittest discover -s tests -p "test_native_lifecycle_synthetic.py" -v
    py -3.12 -m unittest discover -s tests -v
Expected: 25 new tests and 276 total given the user's reported 251 baseline.
Transfer the four new experiments/*.py and config/native_recovery_synthetic_v3.json
to the existing shared directory, leaving the three observer modules unchanged.

From the ROS-sourced container shell:
    cd /home/ubuntu/shared/mlcarp_v3
    (
        export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        python3 -m experiments.run_native_lifecycle --case S01 --case S02 --case S04 --case S06 --output native_recovery_evidence/step50c_smoke_01
    )
After smoke verification only, run the full cohort in a fresh subshell:
    (
        export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        python3 -m experiments.run_native_lifecycle --output native_recovery_evidence/step50c_full_01
    )
Allow roughly 10–15 minutes for all 18 cases, excluding evidence transfer.
Use a fresh path for every invocation. On any failure retain the evidence,
do not rerun with relaxed checks, and inspect fixture_console.txt and
observer_console.txt. No robot motion is required.

Independent verification from either machine, with the new config installed:
    python3 -m experiments.verify_native_lifecycle --root native_recovery_evidence/step50c_full_01
For smoke include the four --case options. Windows path may point at the
copied evidence directory instead. A full result requires verified true,
planned 18, passed 18. No motion readiness or autonomous recovery conclusion
follows from this synthetic test.

## Local validation boundary
No ROS installation is available in the packaging environment. The 25
offline tests exercise contract guards and verifier predicates, including
positive and negative fabricated evidence for all 18 scenarios. They do
not exercise actual ROS serialization, action servers, or middleware.
The available reconstructed earlier regression suite (198 tests) plus the
25 new tests passed together (223 tests). The full Windows 251 baseline
must be rerun together with the new tests, and the target Humble live smoke
must pass before running the full cohort.
