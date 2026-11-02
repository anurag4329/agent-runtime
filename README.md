# agent-runtime

A bug-fixing agent: given an issue written the way users write them, it finds the cause in a
Python codebase, edits the code, and proves the fix by running the tests in a locked-down
Docker sandbox. The repo is as much about **evaluating** an agent as building one. Every run
records a full trajectory, failures are classified automatically, and the harness changes
below were made by reading those trajectories.

```
$ uv run agent run page-offset --model qwen2.5:14b-instruct
[ 1] plan             Plan: The current pagination implementation is incorrect as it returns items 11-20 ...
[ 2] search           {"pattern": "pagination|page|limit", "path": "."}
[ 3] read_file        {"path": "ledger/paginate.py", "start_line": 15, "end_line": 22}
[ 4] replace_in_file  {"path": "ledger/paginate.py", "old": "start = page * per_page", "new": "start = (page - 1) * per_page"}
[ 5] run_tests        {"target": "tests/test_dates_pages_text.py"}  →  ALL TESTS PASSED
[ 6] finish           Corrected the pagination start index calculation to align with 1-based page numbering.
[ 7] verify           passed=31 failed=0        ← the harness reruns the full suite itself
```

## Results

The benchmark: `ledger`, a small invoicing library ([`bench/project`](bench/project): money
parsing, tax rounding, pagination, dates, invoices, 31 tests). [`bench/bugs.yaml`](bench/bugs.yaml)
seeds 10 realistic bugs into it: off-by-one pagination, banker's rounding where accounting
needs half-up, a cent lost when splitting a bill, month-end overflow, and more. Each comes with an
issue that describes symptoms, never files. `agent check` proves the clean project passes and
every bug breaks at least one test. The model is qwen2.5:14b running locally (temperature 0),
with a budget of 20 actions and one retry.

### Run 1: baseline harness, 4 / 6 solved

| Bug | Outcome | Actions | Tool errors | Time |
|---|---|---:|---:|---:|
| page-offset | ✅ solved | 5 | 0 | 31 s |
| month-end | ✅ solved | 6 | 0 | 47 s |
| discount-bounds | ✅ solved | 6 | 0 | 39 s |
| truncate-overflow | ✅ solved | 7 | 0 | 50 s |
| bankers-rounding | ❌ edit_rejected | 21 (budget) | 7 | 92 s |
| split-remainder | ❌ wrong_fix | 20 (budget) | 5 | 362 s |

Reading the two failed trajectories ([`results/baseline-v1_qwen2.5-14b`](results/baseline-v1_qwen2.5-14b/trajectories)):

- **bankers-rounding: the right fix, sent to an invented file.** The model assumed a `src/`
  layout. It eventually read `ledger/money.py` and wrote exactly the right change, but sent it to
  `src/ledger/money.py` four times in a row, each time getting "no such file". Its first
  searches were also aimed at an invented file and quietly returned "no matches", so it believed
  the code wasn't there.
- **split-remainder: one bad edit it could never undo.** Its first edit left `ledger/tax.py`
  unparseable, so every test failed at collection. After that, every `old` snippet it tried was
  from a file version that no longer existed, and it spent the rest of its 20 actions on that.

Neither failure is about understanding the bug. Both come from the harness letting a small
mistake become unrecoverable.

### Three harness changes, each from one observed failure

| Change | Prompted by |
|---|---|
| "No such file" errors suggest the real path (`Did you mean: ledger/money.py?`) | the invented `src/ledger/money.py` |
| `search` on a path that doesn't exist is an error, not "no matches" | searches that silently found nothing |
| Edits that would leave a `.py` file unparseable are rejected and the file kept; successful edits echo the edited region | the broken `tax.py` |

### Run 2: improved harness, 6 / 6 solved

The two earlier failures, plus the four bugs the agent had never been run on, which are the
fair test of whether the changes generalise:

| Bug | Seen before? | Outcome | Actions | Tool errors | Time |
|---|---|---|---:|---:|---:|
| bankers-rounding | failed in run 1 | ✅ solved | 17 | 6 | 79 s |
| split-remainder | failed in run 1 | ✅ solved | 6 | 1 | 51 s |
| page-count | new | ✅ solved | 9 | 0 | 48 s |
| paren-negative | new | ✅ solved | 13 | 5 | 86 s |
| slug-dashes | new | ✅ solved | 13 | 0 | 72 s |
| business-days-inclusive | new | ✅ solved | 8 | 1 | 44 s |

Tool errors in both runs, by kind:

| Error | Run 1 | Run 2 |
|---|---:|---:|
| invented path (`src/...`) | 7 | 9, all now recovered via the suggestion |
| `old` text not found | 5 | 1 |
| edit would not parse (blocked, file kept) | n/a | 1 |
| path outside the workspace (blocked) | 0 | 2 (`list_files("/")`) |

How to read this honestly:

- **The model's habits did not change; the harness made them survivable.** qwen still invents
  a `src/` layout on most tasks. The difference is that each wrong path now costs one action
  instead of the whole task.
- **bankers-rounding was a model reasoning failure too.** In one run-2 attempt made before the
  `search` fix (that trajectory was discarded when the harness changed), the model found the file
  thanks to the path hint and then "fixed" half-up rounding by adding 0.005 *and* rounding half-up
  (rounding twice; 5 tests failed). In the
  recorded run it chose the correct one-line change. With one run per task, that difference may
  be luck as much as harness.
- **This is a small sample.** It is 12 agent runs over 10 bugs on one small codebase. The four
  unseen bugs solved on the first try are encouraging evidence, not a benchmark score. The four
  tasks run 1 solved were not re-run under run 2's harness.

## How it works

```mermaid
flowchart LR
    I[issue text] --> P[planner<br/>one call, no tools:<br/>hypothesis + where to look]
    M[(fix memory)] -. similar past fixes .-> P
    P --> X[executor loop<br/>≤ 20 actions]
    X -->|tool call| T[tools<br/>list · read · search ·<br/>replace_in_file · run_tests]
    T -->|result or error| X
    T -->|run_tests| S[Docker sandbox<br/>no network · read-only ·<br/>512 MB · 1 CPU · non-root]
    X -->|finish| V[verifier<br/>full suite in sandbox +<br/>tests unchanged?]
    V -->|fail, 1 retry| X
    V -->|pass| OK[success → trajectory + memory]
```

- **Planner, executor, verifier.** The plan call has no tools, so the model commits to a
  hypothesis before acting. The verifier ignores the model's own "finish" and reruns the whole
  suite. It also hashes every test and config file before and after, so changing what the tests
  expect can never count as a fix. (The edit tool also refuses those files; this is the second line.)
- **Guardrails live in the tools, not the prompt:** paths are confined to the workspace,
  tests are read-only, an edit's `old` text must match exactly once, unparseable edits are
  refused, and outputs are truncated. A model ignoring its instructions still cannot get past them.
- **Sandbox.** The agent's code only ever runs inside `docker run --network none --read-only
  --memory 512m --cpus 1 --pids-limit 128 --user 1000`, under a timeout. A test in the suite
  tries to open a socket and write outside the workspace, and asserts that both fail.
- **Robust to messy model output.** Tool calls written as JSON in the message text, a habit of
  some local models, are recovered and counted. Malformed arguments become tool errors the
  model can correct. Three identical calls in a row trigger a "try something else" nudge.
- **Fix memory.** After a verified fix, the issue, files and summary are stored. Similar past
  fixes (by word overlap) are offered to the planner as hints, never as patches. The threshold
  comes from the seeded issues: the one related pair (the two pagination bugs) scores 0.087, and
  every unrelated pair 0.043 or less. With mostly unrelated bugs, this benchmark cannot show
  whether memory helps; it is built and tested, not yet measured.

### Trajectory metrics

Every run is saved as JSON with each step's tool, arguments, result, timing and tokens.
[`evaluate.py`](src/agent_runtime/evaluate.py) derives:

- **The outcome:** `success`, `no_edit`, `edit_rejected`, `wrong_file` or `wrong_fix`.
- **Effort:** actions, tool errors, text-only turns, tool calls written as text, and test runs.
- **Localisation:** whether the agent read the buggy file before its first edit (it did on all 12 recorded runs).

## Running it

```bash
uv sync
docker build -t agent-runtime-sandbox:latest sandbox   # the test-runner image
uv run agent check                                     # validate the seeded bugs
uv run agent run month-end                             # one task, prints the trajectory
uv run agent bench --tasks page-count,slug-dashes      # resumable; writes results/<model>/
uv run agent bench --memory results/memory.json        # with fix memory
uv run pytest -q                                       # 31 tests; the agent loop is driven by a scripted model
```

`LLM_BASE_URL` and `--model` select any OpenAI-compatible endpoint with tool calling: Ollama,
llm-gateway (a separate repo), or a hosted model. `--sandbox local` runs the tests in a plain
subprocess for development; it offers none of the isolation above.

## Tracing

With `OTEL_EXPORTER_OTLP_ENDPOINT` set, a run is one trace: `agent.run <task>` with the outcome
and total tokens, `agent.plan` and one `agent.llm` span per model call (tokens, how many tool
calls it made, whether it wrote the call as text), one `tool <name>` span per tool call with its
arguments and an error status when the tool refused, and `agent.verify` with the test counts.
Every model call carries a W3C `traceparent`, so through llm-gateway (a separate repo) the
gateway's routing, fallback and upstream spans nest under each `agent.llm`. The trace id is
saved in the trajectory and printed by `agent bench`.

A real run of `month-end` through the gateway, 52 spans across the two services (the full
tree, with the gateway's failed OpenAI attempts and the circuit breaker opening mid-run, is in
llm-gateway's README):

```
agent.run month-end        40687 ms  success=True input_tokens=7938 output_tokens=752
  agent.plan               12041 ms  input_tokens=169 output_tokens=143
  agent.llm                 5278 ms  → tool search              4 ms
  agent.llm                 6684 ms  → tool read_file           0 ms
  agent.llm                 8083 ms  → tool replace_in_file     1 ms
  agent.llm                 4325 ms  → tool run_tests         380 ms
  agent.llm                 3574 ms  → tool finish
  agent.verify               314 ms  passed=31 failed=0
```

98% of the run is inside model calls; the plan alone is 30%. The tools, including two
sandboxed test runs, total under 700 ms. If this agent needs to be faster, the lever is the
model and the prompt size (input tokens grow from 169 to 2,070 over the run as the transcript
accumulates), not the harness. Tracing is a no-op when the variable is unset. Set `LLM_API_KEY`
when the endpoint is llm-gateway.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Edit by exact `old` → `new` replacement | Unambiguous, easy to verify and to show in a trajectory; no diff-format parsing | Models must copy text exactly; the echoed region and precise errors are what make that workable |
| Separate plan call without tools | Forces a stated hypothesis that the trajectory can be checked against | One extra model call per task |
| Success only via the independent verifier | Models claim "fixed" before they are (tested: a scripted premature `finish` is retried) | A full test run per attempt |
| One retry, not more | A second chance with the real failure output helps; open-ended retries hide a broken approach | Some fixable tasks stop early |
| Seeded bugs in a small, fully understood codebase | Every task has a known cause and a test that proves the fix | Far easier than real repositories (SWE-bench style); results do not transfer directly |

## Project layout

```
src/agent_runtime/
  agent.py       planner → executor loop → verifier, trajectories, protected-file hashing
  tools.py       workspace-confined tools and their JSON schemas
  sandbox.py     Docker and local test runners, pytest output parsing
  llm.py         OpenAI-compatible tool calling, text-call recovery, scripted model for tests
  memory.py      episodic fix memory
  tasks.py       seeded-bug tasks materialised into fresh workspaces
  evaluate.py    outcome classification and trajectory metrics
  cli.py         agent check | run | bench
  telemetry.py   OpenTelemetry provider and traceparent injection
bench/project/   the target library and its tests
bench/bugs.yaml  10 seeded bugs with user-style issues
sandbox/         Dockerfile for the test runner
results/         both benchmark runs: summaries and every trajectory
```
