# DeepSeek V4.1 Flash 1214 on two Sparks

The optional `deepseek` profile serves `ds1214` through `default` and `vision`. Switch profiles using the console. Select `deep` to restore GLM. Drain inference first. The two engines share the workers and cannot be loaded together.

## Installation

1. On worker1 prepare the [pinned Mia recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/f740dc9de257266fe952ec2173fe01d8b4baa88d) at `~/ds1214`. Follow its setup for the EXL3 mul1 weights, Engram tables, local SSH and RoCE addresses, vision, AOT assets and stock image on both ranks. The tested site uses one rail, four slots and expert pruning disabled.
2. On the primary, run `patches/ds1214/build.sh /path/to/prepared-mia-checkout` with the same stock image and Docker build cache. This adds numeric HTTP effort and support for image embeddings during chunked prefill. The pinned base image tag on both workers must match `Dockerfile.pieces`.
3. With DeepSeek stopped, run `patches/ds1214/stage.sh /path/to/prepared-mia-checkout`. It verifies and caches the vision shard and index under `.cache/ds1214-vision` on the primary, patches the pinned vision scripts, and installs the new binary on both workers. Stock images remain available.
4. Set `models.ds1214.extra_args.dspark_dir` in the local overlay to the absolute path of this directory. The primary needs its checkout's virtual environment, a systemd user manager, GPU Docker access, and batch SSH to the configured worker targets. Worker 1 must permit loopback-only reverse SSH forwarding. Reserve port 8019 on worker 1 and loopback port 18951 on worker 1 and the primary. The launcher skips preparation.
5. Activate the profile. Run `patches/ds1214/health.sh`, check authenticated chat and image requests, then check Prometheus and the SparkStation Grafana dashboard. Wait for gateway publication before testing. Run the following from the repository root on idle hardware to check that two short requests finish while a long prompt is still being processed.

```sh
PYTHONPATH=. .venv/bin/python patches/ds1214/check-sharing.py
# Use ffmpeg to generate test images and clips for the live vision alias.
PYTHONPATH=. .venv/bin/python patches/ds1214/check-vision.py
```

## Concurrent inference and vision

Both ranks use TensorFold's piece scheduler with four concurrent prefills and a 50% share while another request is decoding. The default whole-prompt path can hold up other users for minutes. See the [upstream scheduler](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/sched.zig) and [another Spark configuration](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/main/config/prod-zig.env.example).

Mia patch 0074 binds CUDA vision rows for whole prompts. The additional `piece-vision.patch` keeps the image rows and virtual IDs per slot until the last piece or cancellation. It skips the combined text-only kernel for mixed rounds. Image placeholders alone cannot identify pixels, so these prompts skip prefix lookup and snapshots.

`VISION=0` only suppresses the recipe's local sidecar. Both ranks still use native images. The primary runs the encoder, and a transient systemd user service forwards the encoder protocol over SSH. Health checks traverse the tunnel. The decoder collapses only adjacent byte-identical JPEGs while retaining the first timestamp of each run and the total clip duration. Moving scenes still use the original sampling budget.

Completely uniform inputs can lose their color in the vision model. The encoder gives constant chromatic fields a 10% neutral margin on each side. It represents a uniform grayscale field on the minimum square grid with no border. These cases preserve the center color but can change what the model infers about edges and geometry. Other images use the original resize and padding path. The health check uses a dedicated RPC instead of an intentional media error.

## Memory

The 2,097,152-token pool failed admission here. The wrapper uses 1,114,112 shared tokens with a 1,048,576 per-request ceiling. Admission target and hard floor are 3.5 and 2.5 GiB. The runtime guard still stops a rank below 2.5 GiB for four seconds or below 1 GiB immediately. The row graph cache is limited to 24 windows (48 entries for split head and tail graphs) with a 4.5 GiB capture floor. See [the related two-Spark report](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158). Available memory around 5–6 GiB triggers the site's 8 GiB critical alert. Avoid concurrent GPU jobs. A successful health check alone does not establish headroom for long concurrent requests.

## Reasoning

Send standard chat `reasoning_effort`. SparkStation also reads nested `chat_template_kwargs.reasoning_effort` and `reasoning.effort`. Client defaults apply when intent is absent. Explicit off disables thinking.

| Client | minimal | low | medium | high | xhigh | max |
| --- | --- | --- | --- | --- | --- | --- |
| Stock named levels as rendered | 50 | 50 | 75 | 75 | 75 | 100 |
| SparkStation numeric build | 25 | 50 | 63 | 75 | 88 | 100 |

The three extra values are SparkStation choices. The model receives an effort hint, with no guaranteed token count. Callers may also send 1–100 directly. The numeric mapping is restricted to the exact numeric served ID.

Sparky sends top-level effort. OMP can send nested effort. A boolean-only client cannot communicate the selected level. For Pi's SparkStation default model, keep the existing enable switch and add this field inside `compat.chatTemplateKwargs`:

```json
"reasoning_effort": {"$var":"thinking.effort","omitWhenOff":true}
```

Set `thinkingLevelMap.minimal` to `minimal` and `thinkingLevelMap.max` to `max` to preserve both endpoints.

## Opt-in v3 trial

The default remains v2. Build the candidate on the primary with
`patches/ds1214/build.sh /path/to/prepared-mia-checkout v3`. Retain the v2
vision image. The v3 rank image adds output instrumentation, enables session
reuse with four slots, caps idle snapshots at eight and targets a 33% prefill
share during competing decode. The share is a scheduler target. Long uncached
prompts can take longer when another stream is generating. The existing memory
floors and pool size stay in place.

TensorFold labels multi-slot sessions as unverified on hardware. The candidate
uses the existing recipe's disk tier with a separate private directory
`~/.cache/ds1214-v3-sessions` on each worker and an 8 GiB budget per rank.
Treat saved state as sensitive. It can persist across restarts. Cache matching
is by token prefix across clients on the shared engine. Image prompts bypass
lookup and snapshotting in the chunked scheduler.

### During a maintenance window

1. Drain traffic and stop the supervised model. Check both workers for free
   disk space and confirm the old rank and vision images remain available.
2. Run `patches/ds1214/deploy-ranks.sh v3` from the primary. It verifies the
   same executable on both nodes. After both succeed, set the local selector
   with `touch .cache/ds1214-use-v3` and start DeepSeek through the supervisor.
3. Verify health, both rank logs, the session store, memory on both nodes and
   the two metrics `tensorfold:output_tokens_last_second` and
   `tensorfold:prompt_tokens_cached_total`. Verify the stock launch environment
   has not overridden the candidate's scheduler and session settings.
4. With traffic still drained, run
   `PYTHONPATH=. .venv/bin/python patches/ds1214/check-cache.py` followed by
   the sharing and vision checks above. Inspect per-request timings, cache
   restores and both ranks for errors. Repeat a long-context case and test
   cancellation before allowing normal traffic. A cache hit alone cannot
   establish correctness.
5. Roll back on wrong answers, unstable memory, missing restores or a stall.
   Stop the supervised model, remove only the v3 selector, then restart and
   verify v2. The v2 images and cache directories are separate. Removing the
   selector does not erase saved state.

### Monitoring

Use a dedicated one-second Prometheus scrape job named `sparkstation-output`
in homecloud-infra. Discover only ds1214 and retain only
`tensorfold:output_tokens_last_second`. Keep the regular backend job for
all other counters. Verify the extra scrape does not duplicate backend
counters or introduce scrape timeouts before publishing the dashboard.
Back up the current dashboard and Prometheus config before changing either.

The gauge counts chat tokens as batches are committed across streams,
including reasoning tokens, in the preceding complete monotonic second.
Partial seconds can have smaller totals. Sampling jitter can miss or repeat
a bucket. The chart uses the latest sample at one-second resolution and
the highest one-second sample in each wider display interval. Refresh cadence
controls when the browser updates. The adjacent throughput panel still
includes idle time and attributes TensorFold tokens at completion.

## Mia v1.4.5 with SparkStation v4

This deployment uses the same 1214 mul1 checkpoint, TensorFold revision, stock
runtime libraries, AOT assets and node configuration as v3. The pinned Mia
revision is `e3571c7a4017cc47455e8a69ea9649f9c5df6448`. Both TP executables
must be upgraded together. Mia now handles chunked image prefill and image
cache keys. We retain the numeric effort patch, output counter, constant-field
handling and adjacent duplicate frame removal.

From the primary, with v3 still running and the pinned Mia checkout available
at `$kit`, prepare the new scripts and images without selecting them.

```sh
patches/ds1214/build-v4.sh "$kit"
patches/ds1214/stage-v4.sh "$kit"
patches/ds1214/deploy-ranks.sh v4
```

Staging creates a separate `~/ds1214-v4` on worker1 and copies the local node
settings from `~/ds1214/scripts/local.sh`. It expects a fresh destination.
v4 uses separate private session directories on both workers with an 8 GiB
disk budget each. It keeps the 1,114,112-token shared pool, four slots,
1M per-stream ceiling, 2.5 GiB hard floor and 3 GiB serving reserve.
Pacing is off so the gateway receives tokens as they are generated.

During a drained maintenance window, stop ds1214 through the supervisor
**before** changing any selector. Keep the v3 selector in place, create
`.cache/ds1214-use-v4` and start ds1214 with the deepseek profile. The v4
launcher starts the warmed vision encoder on worker1 (rank 0) by default.
If that arrangement lacks memory, stop the stack and also create
`.cache/ds1214-primary-vision` to use the primary encoder and SSH tunnel
with the v4 ping protocol. That path requires the v3 vision shard and index.
Run the health, cache, sharing and vision checks after startup. Compare the
same benchmark prompts and check Grafana for output and restored tokens.
To revert, stop v4, remove the v4 and placement selectors, and start v3.

On the December 17 installation both selectors are present. Keep primary vision
selected on this cluster. With vision warmed on worker1, two launches measured
5.26 and 5.31 GiB available after boot, below the required 5.5 GiB. Moving the
encoder to the primary left 7.45 GiB on worker1 at boot. These are local
measurements, not guarantees for another machine or sustained workloads.

## December 31 candidate (v5)

This is a local build of [Mia v1.7.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/releases/tag/v1.7.2)
at `308cad0fea33d3fddb29c8f4a483b84fa8ae1882`. It uses the v4 builder and
existing runtime layers, both updated TensorFold executables, the v1.7.2
launcher, engine patches and vision sources, and SparkStation's numeric,
metrics and vision fixes. Keep the existing prepared assets and model. This
is not a stock upstream container upgrade.

From the repository root, set KIT to the recipe checkout at v1.7.2 and
BUILDER to a checkout containing the v1.4.5 commit. A full clone can serve
both. The stage command expects a new worker directory. Confirm the site
local.sh disables EXPERT_TOPP, points at the existing weights and names the
correct peer. Level 1 keeps piecewise prefill and does not request level 2
pruning. Inspect the actual rank environment since local.sh can override
settings. Keep the existing guardrails, primary encoder and separate session
directories. The primary requires the previously staged vision weights.

```bash
patches/ds1214/build-v4.sh "$KIT" "$BUILDER"
patches/ds1214/stage-v4.sh "$KIT" v5
patches/ds1214/deploy-ranks.sh v5
# Only during an idle maintenance window, with v4 already selected underneath
sparkstation models stop ds1214 --no-gateway-refresh
touch .cache/ds1214-primary-vision .cache/ds1214-use-v5
sparkstation models start ds1214 --profile deepseek
patches/ds1214/health.sh
PYTHONPATH=. .venv/bin/python patches/ds1214/check-cache.py
PYTHONPATH=. .venv/bin/python patches/ds1214/check-sharing.py
PYTHONPATH=. .venv/bin/python patches/ds1214/check-vision.py
.venv/bin/python -m gateway.qualify --alias default --summary /tmp/qualification.json
```

Rollback by stopping ds1214 before removing only the v5 selector, then
starting the same profile. Keep the v4 selector and primary vision flag.
The launcher records the observed rank image digest and the installed HF
metadata revision for capability discovery. See the
[chat contract](../../gateway/INFERENCE.md) for monitoring and interpretation.
