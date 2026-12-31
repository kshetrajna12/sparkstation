# DeepSeek qualification, 2026-12-31

[Client contract](INFERENCE.md) · [Operator recipe](../patches/ds1214/README.md)

DeepSeek V4.1 Flash 1214 numeric, EXL3 mul1 revision
`d6b31baf100cc5952ca854a1111f7bbf0bf7545f`, two Spark ranks with the
primary vision encoder. Mia v1.7.2 with level-1 prefill, no expert pruning.
The engine reported a 1,048,576-token context, 1,048,575 maximum output and
262,144 default output. The context is shared between input and output.
We did not test the full million-token limit.

## Decisions

Keep explicit Off and the six native hints. All six nonstream echoes matched
25, 50, 63, 75, 88 and 100. Off produced no reasoning in 27/27 routine
trials. Omission on the console key inherited High. The matched median
increase from Minimal to Low was five reasoning tokens. For the remaining
adjacent pairs it was zero or one. These hints do not produce distinct
latency classes. Low cannot promise a deadline.

On the older build, numeric 10 took 1.06 s for a short follow-up versus
0.68 s at Low. On the longer follow-up with tools, Low with hard caps
of 64 or 128 reasoning tokens produced an unwanted tool call on two of
three trials at each cap. No cap was added. Changing the hint itself changes
the leading tokens, so compare cache counts before attributing a delay to
reasoning. Use Off explicitly for tasks where the application wants it.

## Live gateway

Three repetitions with different seeds at temperature 0.6, 2,048 total
output tokens, randomized order. Timings are client-side medians in seconds.
First generated, reasoning and end-to-end columns span nine routine cases,
including two-tool calls. The two answer columns are task-specific. Medians
use only present observations. The long follow-up contains about 5,700
prompt tokens with prior tool results. Cold and warm requests are mixed.

| Intent | First generated | Chat answer | Tool-history answer | Reasoning tokens | Reasoning s | End-to-end | Task checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| omitted | 0.27 | 0.72 | 3.65 | 48.00 | 0.69 | 1.55 | 24/27 |
| off | 0.23 | 0.21 | 0.25 | 0.00 | – | 0.37 | 27/27 |
| minimal | 0.35 | 0.72 | 3.34 | 39.00 | 0.55 | 1.33 | 25/27 |
| low | 0.35 | 0.62 | 3.44 | 44.00 | 0.71 | 1.35 | 25/27 |
| medium | 0.35 | 0.56 | 3.88 | 46.00 | 0.71 | 1.54 | 24/27 |
| high | 0.27 | 0.75 | 3.65 | 48.00 | 0.66 | 1.54 | 24/27 |
| xhigh | 0.35 | 1.15 | 5.69 | 47.00 | 0.73 | 1.56 | 24/27 |
| max | 0.35 | 1.15 | 0.79 | 43.00 | 0.73 | 1.65 | 26/27 |

All 216 streams ended with DONE, without truncation or mixed reasoning/answer
deltas. All 24 two-call tests had the right arguments. The 17 failed task
checks were non-exact answers to the yes/no follow-up, with no additional
calls. The coding check accepts a correct function or return statement as well
as the requested expression. **None of the 24 coding answers met the stricter
expression-only format.** These small, synthetic checks are not evidence of
general intelligence gains.

Historical aggregate SSE timings, December 18 through December 31 before
testing, showed 24 of 743 completed reasoning-to-content streams without
tools in the 30–40 second band and 102 longer. Median reasoning count in
that band was 2,036 tokens. No effort, task or client attribution is possible
from those records. The short synthetic chat did not reproduce that tail.

## Engine and cache

Matched direct synthetic benchmark against the saved December 17 v1.4.5
run, same prompts, three repeats and thinking off. No HTTP errors. Small
differences may be noise.

| Tokens/s | v1.4.5 | v1.7.2 | Change |
|---|---:|---:|---:|
| Cold prefill, ~8K | 1688.89 | 2027.25 | +20.0% |
| Single decode | 53.14 | 55.52 | +4.5% |
| Two concurrent, aggregate | 81.57 | 79.05 | −3.1% |
| Four concurrent, aggregate | 111.99 | 117.26 | +4.7% |

Four cold sessions each reported zero cached tokens. Reversing their order
and appending turns reused 8,208 tokens each, taking 1.19–1.25 s versus
6.46–16.41 s cold. Short requests finished during a 65K prefill. The 52K
repeat and image/video isolation checks passed. Worker 2 remained below
the site's 8 GiB memory alert threshold. Keep memory guards enabled.

## Hard task, scored separately

The five-digit counting problem has an independently enumerated answer.
All failures reached the 2,048-token output ceiling. This measures success
within that allowance. It does not tell us whether a longer run would solve
the task.

| Effort | v1.4.5 correct | v1.7.2 correct | v1.7.2 median first visible |
|---|---:|---:|---:|
| Off | 0/3 | 0/3 | 0.19 s (no correct completion) |
| Numeric 10 | 1/3 | 1/3 | 22.85 s (one visible answer) |
| Minimal | 3/3 | 3/3 | 21.90 s |
| Low | 2/3 | 3/3 | 23.94 s |

Run the following from the project root to repeat the new engine tests.
Check the JSON reports even on exit 1. The command reports failed checks
without discarding the other observations.

```bash
.venv/bin/python -m gateway.qualify --cases chat,explain,arithmetic,research,coding,history,tools,cache,followup --summary /tmp/daily.json
.venv/bin/python -m gateway.qualify --cases constraint --levels off,10,minimal,low --summary /tmp/challenge.json
```
