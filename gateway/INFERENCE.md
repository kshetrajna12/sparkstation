# SparkStation chat contract · v1

[Measured results and limitations](QUALIFICATION.md)
Sparky owns the conversation, task intent and tools. Keep canonical history independent of the execution model. SparkStation owns translation and dispatch. Use the existing OpenAI base URL and registered key. No change to legacy chat or model-list requests is required.

## Discovery and invalidation

Fetch capabilities once on connection or alias selection. Use the same key for chat because defaults and access can differ. This example uses the primary’s loopback address.

```bash
base=http://127.0.0.1:8000/v1
auth="Authorization: Bearer $SPARKSTATION_API_KEY"
caps=$(curl -fsS -H "$auth" "$base/models/default/capabilities")
gen=$(jq -er .generation <<<"$caps")
jq '{model,revision,generation,reasoning,inputs,tools,prompt_cache}' <<<"$caps"
```

The authenticated route supports a quoted ETag and `If-None-Match` (304). Cache by server, alias and client identity. A null means unknown. An empty levels list means no verified portable mapping. Keep using ordinary chat on an unqualified model and avoid assuming optional features. 401 indicates a missing or unregistered key, 403 a denied alias, 404 an unknown route and 503 an unavailable or transitioning route. Respect Retry-After.

For each chat, optionally pin the generation and compare `X-SparkStation-Generation` on the response. On 409, rediscover and rebuild model-specific messages, context allocation, modality and tool schemas from canonical state. Preserve history, tool results and call IDs. The rejected request was never dispatched. A missing header on an older gateway or during a transition means compatibility is unconfirmed. Refresh asynchronously. Never replay partially delivered responses or side effects blindly. This is a dispatch check against the gateway’s current snapshot (supervisor TTL 2 s), not a lock on the cluster. In-flight streams retain their original upstream.

Generation covers the supervised instance, served name, backend, advertised limits, revision/build when known, mapping and effective client default. A restart may invalidate it conservatively. KV eviction does not. A replacement that bypasses the supervisor and keeps an identical identity cannot be reliably detected. Always switch through the supervisor.

## Chat and streaming

```bash
curl -fsS -iN -H "$auth" -H 'Content-Type: application/json' \
  -H "X-SparkStation-If-Generation: $gen" \
  -H 'X-SparkStation-Diagnostics: 1' \
  "$base/chat/completions" -d '{
    "model":"default","messages":[{"role":"user","content":"Return only 6 times 7."}],
    "reasoning_effort":"off","stream":true,"stream_options":{"include_usage":true},
    "max_tokens":128
  }'
```

Selected fields from a successful response to this request follow. Role and finish frames are omitted for brevity.

```text
HTTP/1.1 200 OK
X-SparkStation-Generation: <same generation as discovery>
X-SparkStation-Prompt-Scope: <scope>
X-SparkStation-Prompt-ID: <opaque digest>

data: {"choices":[{"delta":{"content":"42"}}]}

data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}}

data: [DONE]
```

Use `off` for an explicit no-thinking request where supported. Omit the field to inherit the client policy, then backend default. Choose `minimal`, `low`, `medium`, `high`, `xhigh` or `max` for increasing requested deliberation. Use the level names directly. Inspect `reasoning.mappings` for collapsed or native settings, never copy those fields into the client. DeepSeek numeric effort is a hint in the first tokens, not a time or token ceiling. Changing it can invalidate the entire prefix. Hard output limits include reasoning. Allow room for the answer and check finish_reason. Tools can finish without visible prose.

Measure from dispatch to first nonempty delta (reasoning, answer or tool), first nonblank content and first tool call separately. Consume reasoning_content or reasoning privately, show only content and assemble tool_calls by index. Read the final usage even after finish_reason and drain through [DONE]. Use the last cumulative usage, never sum snapshots. Missing counters are unknown. Fresh tokens equal prompt_tokens minus prompt_tokens_details.cached_tokens. Reasoning tokens are included in completion_tokens and reported in completion_tokens_details.reasoning_tokens when supported.

## Prefix reuse and diagnostics

Opt in with `X-SparkStation-Diagnostics: 1`. Compare `X-SparkStation-Prompt-ID` only within one generation, client and `X-SparkStation-Prompt-Scope`. A proxy restart rotates the scope. On an append, send `X-SparkStation-Prefix-Messages: N` for the old message count. Compare the returned `X-SparkStation-Prefix-ID` with the old Prompt-ID. These opaque keyed digests cover normalized gateway inputs including message and tool ordering and reasoning settings. They exclude transport, ordinary sampling and output length. Keep them in memory. No prompt storage or extra inference call is required.

A changed ID flags changed input. An unchanged ID with fewer cached tokens shows lost reuse despite equivalent gateway input. It cannot prove eviction. The backend may retokenize, transform media, skip short prefixes, round to blocks, reject a snapshot, or lose residence under competing foreground/background work. Keep stable instructions and tool schemas first. Never delete history on a cache miss.

Prometheus exposes `sparkstation_gateway_stream_seconds` by alias and phase (generated, visible, tool, reasoning) and `sparkstation_gateway_stream_tokens_total` by alias and kind (fresh, cached, reasoning, completion). These cover SSE, with usage counters only when returned. Reasoning duration estimates the interval from the first reasoning delta to answer/tool onset. Network buffering affects timings. Existing first-byte and backend per-second decode metrics keep their separate meanings.

## Operator qualification

```bash
.venv/bin/python -m gateway.qualify --alias default --reps 3 --summary /tmp/qualification.json > /tmp/samples.jsonl
```

Run after installation, or add `--watch` to qualify immediately and on generation changes. Run one watcher in an idle maintenance window. It generates real traffic and can displace other sessions. Discovery selects the levels plus omitted. Narrow with `--cases chat,followup,tools` or `--levels off,minimal,low`. The local console key stays in memory. The default 2,048-token test limit deliberately exposes truncation. Repeat difficult cases with a larger limit before drawing quality conclusions. Exit 1 indicates a failed check, 2 an interrupted run. Compare per-case distributions and task pass counts across generations. The paired section compares adjacent levels within a task and seed, excluding truncations and missing usage. An echo confirms control delivery only. A null echo means the backend did not report it. The p95 of three trials is the worst observed trial. Tool checks validate names, arguments and multiplicity without executing calls. Research is closed-note attribution. Rubrics and seeded samples are regression probes, not a general benchmark.

For a new model add an exact served-name profile and a tested dialect in reasoning.yaml. Keep unverified fields unset. Registry routes come from supervisor/gateway_sync.py. Re-run qualification before promoting a mapping. The proxy uses the existing supervisor state cache and never calls an engine on behalf of capability discovery.
