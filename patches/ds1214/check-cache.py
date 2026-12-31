"""Post-install only. Exercise separate histories across four concurrent slots."""
import asyncio
import secrets
import time

import httpx

from supervisor.config import settings


async def probe(client, history, code, previous=None):
    warm = previous is not None
    messages = [{"role": "user", "content": history}]
    if warm:
        messages += [{"role": "assistant", "content": "Ready."},
                     {"role": "user", "content": "Repeat only the original code."}]
    start = time.monotonic()
    response = await client.post("/v1/chat/completions", headers={
        "X-SparkStation-Diagnostics": "1", "X-SparkStation-Prefix-Messages": "1"
    }, json={
        "model": "ds1214", "messages": messages, "reasoning_effort": "none",
        "temperature": 0, "max_tokens": 32,
    })
    result = response.raise_for_status().json()
    elapsed = time.monotonic() - start
    headers = response.headers
    prompt = headers["x-sparkstation-prompt-id"]
    prefix = headers["x-sparkstation-prefix-id"]
    scope = headers["x-sparkstation-prompt-scope"]
    if warm:
        if (scope, prefix) != previous or prompt == prefix:
            raise RuntimeError("Stable prefix or changed input was not identified")
    elif prompt != prefix:
        raise RuntimeError("Single message fingerprint mismatch")
    if result["choices"][0]["message"]["content"].strip() != code:
        raise RuntimeError("Unexpected answer in a separate history")
    usage = result["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    total = usage["prompt_tokens"]
    print(f"warm={warm} cached={cached}/{total} elapsed={elapsed:.2f}s")
    if not (0 <= cached <= total) or (warm and cached < total * 0.75) or (not warm and cached >= 1024):
        raise RuntimeError("Unexpected prefix reuse")
    return elapsed, (scope, prompt)


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", trust_env=False, timeout=300,
        headers={"Authorization": "Bearer " + settings.gateway_console_key},
    ) as client:
        cases = []
        for _ in range(4):
            code = secrets.token_hex(4)
            history = (f"Your code is {code}. Ignore the padding.\n" +
                       "river cloud lake spring " * 2048 +
                       "\nReply with only the code from the first line.")
            cases.append((history, code))
        info = (await client.get("/v1/models/ds1214/capabilities")).raise_for_status().json()
        client.headers["X-SparkStation-If-Generation"] = info["generation"]
        cold = await asyncio.gather(*(probe(client, *c) for c in cases))
        warm = await asyncio.gather(*(probe(client, *cases[i], cold[i][1]) for i in reversed(range(4))))
        if sum(t for t, _ in warm) >= sum(t for t, _ in cold):
            raise RuntimeError("No elapsed time improvement")


if __name__ == "__main__":
    asyncio.run(main())
