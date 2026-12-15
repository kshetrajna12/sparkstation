"""Run against an idle SparkStation profile. Generates real inference traffic.

Example from the repository root:
PYTHONPATH=. .venv/bin/python patches/ds1214/check-sharing.py --words 65536
"""
import argparse
import asyncio
import json
import random
import time

import httpx

from supervisor.config import settings


def make_prompt(size):
    rng = random.Random(491)
    words = rng.choices("road clock boat river ice stone dog bird sky tree door wind cup house".split(), k=size)
    words.insert(size // 3, "\nThe secret passphrase is maple-41532-sunset. Remember this.\n")
    return " ".join(words) + "\nReturn only the secret passphrase given above."


async def generate(client, label, prompt, limit):
    payload = {
        "model": "default", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True},
    }
    start = time.monotonic()
    stamps, content, usage = [], [], {}
    done = False
    async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            event = line[5:].strip()
            if event == "[DONE]":
                done = True
                break
            chunk = json.loads(event)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                text = choice["delta"].get("content")
                if text:
                    stamps.append(time.monotonic())
                    content.append(text)
    if not done or not stamps:
        raise RuntimeError(f"{label} stream incomplete")
    end = time.monotonic()
    print(json.dumps({
        "request": label, "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "first_s": round(stamps[0] - start, 3), "elapsed_s": round(end - start, 3),
        "max_gap_s": round(max((b - a for a, b in zip(stamps, stamps[1:])), default=0), 3),
        "answer": "".join(content)[:60],
    }), flush=True)
    return "".join(content), stamps, end


async def main(words):
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", trust_env=False, timeout=3600,
        headers={"Authorization": "Bearer " + settings.gateway_console_key},
    ) as client:
        models = (await client.get("/v1/models")).raise_for_status().json()["data"]
        if "ds1214" not in {m["id"] for m in models}:
            raise SystemExit("DeepSeek 1214 must be loaded")
        large = asyncio.create_task(generate(client, "long", make_prompt(words), 64))
        await asyncio.sleep(4)
        quick, busy, long = await asyncio.gather(
            generate(client, "quick", "What is 31 plus 11? Respond only with the number.", 32),
            generate(client, "stream", "List the numbers 1 through 300 in order separated by commas.", 256),
            large,
        )
        if quick[0].strip() != "42" or "maple-41532-sunset" not in long[0]:
            raise SystemExit("Answer check failed")
        if max(quick[2], busy[2]) >= long[1][0] or len(busy[1]) < 20:
            raise SystemExit("Short requests did not finish during long prefill")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=65536)
    asyncio.run(main(parser.parse_args().words))
