"""Live regression for image slots, visual cache isolation and video. Requires ffmpeg."""
import asyncio
import base64
import re
import subprocess
import tempfile
from pathlib import Path

import httpx

from supervisor.config import settings


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-loglevel", "error", *args])


def image(color):
    return ffmpeg("-f", "lavfi", "-i", f"color={color}:s=1024x1024",
                  "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-")


def video(colors):
    inputs = []
    for color in colors:
        inputs.extend(["-f", "lavfi", "-i", f"color={color}:s=1920x1080:r=24:d=5"])
    n = len(colors)
    concat = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        ffmpeg(*inputs, "-filter_complex", concat, "-c:v", "libx264", "-preset", "ultrafast", str(path))
        return path.read_bytes()


async def predict(client, media, kind, expected):
    if kind == "image":
        prompt = "Name the only color shown. Answer with a single basic color word."
        mime = "image/png"
    else:
        prompt = "List the three colors shown, in chronological order. Reply only with three basic color names."
        mime = "video/mp4"
    key = kind + "_url"
    data = base64.b64encode(media).decode()
    content = [{"type": "text", "text": prompt},
               {"type": key, key: {"url": f"data:{mime};base64,{data}"}}]
    response = await client.post("/v1/chat/completions", json={
        "model": "vision", "messages": [{"role": "user", "content": content}],
        "reasoning_effort": "none", "max_tokens": 80, "temperature": 0,
    })
    result = response.raise_for_status().json()
    answer = result["choices"][0]["message"]["content"]
    print(kind, expected, result["usage"]["prompt_tokens"], answer, flush=True)
    if re.findall("[a-z]+", answer.lower()) != expected:
        raise RuntimeError(f"{kind} expected {expected}, received {answer!r}")


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", trust_env=False, timeout=300,
        headers={"Authorization": "Bearer " + settings.gateway_console_key},
    ) as client:
        models = (await client.get("/v1/models")).raise_for_status().json()["data"]
        if "ds1214" not in {m["id"] for m in models}:
            raise SystemExit("DeepSeek 1214 must be loaded")
        images = {color: image(color) for color in ("red", "blue", "yellow", "white")}
        for order in (list(images), list(reversed(images))):
            await asyncio.gather(*(predict(client, images[c], "image", [c]) for c in order))
        for colors in (["red", "blue", "yellow"], ["blue", "red", "blue"]):
            await predict(client, video(colors), "video", colors)


if __name__ == "__main__":
    asyncio.run(main())
