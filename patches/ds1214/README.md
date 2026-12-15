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
