"""Opt-in real backend qualification. Only synthetic inputs and numeric results."""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from urllib.parse import quote
import random
import re
import time
from collections import defaultdict
from statistics import median

import httpx


def turns(*texts):
    return [{"role": "assistant" if i % 2 else "user", "content": s}
            for i, s in enumerate(texts)]


CASES = {
    "chat": turns("Can we catch up Thursday?", "Thursday works. Morning or afternoon?",
                  "Morning please. Confirm the day and time of day in one sentence."),
    "explain": turns("In two short sentences explain why a metal spoon feels colder than wood at the same room temperature."),
    "arithmetic": turns("An item costs 240. Take 25% off, then add 8% tax. Return just the final amount."),
    "research": turns("Using only these notes, give the newer count and its source ID. If causality is unproven say 'unknown'. [A] 2020: 16 owls. [B] 2023: 21 owls. What is the latest count and what caused the increase?"),
    "coding": turns("Python: complete def unique(xs) for a list of integers. Deduplicate in first-seen order. Return exactly one expression using dict.fromkeys, with list output, no markdown."),
    "constraint": turns("How many five-digit positive integers have distinct digits, are divisible by 6 and contain exactly two odd digits? Return only the number."),
    "history": turns("Our two project labels are maple and lilac. Use maple.", "Understood.",
                     "Correction: use lilac instead.", "OK.", "Reply only with the active label."),
    "followup": [
        *turns("Check the deployment status using lookup. Summarize any unresolved tickets."),
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {
                "name": "lookup", "arguments": json.dumps({"order": n})}} for n in (42, 71)]},
        *[{"role": "tool", "tool_call_id": f"call_{n}", "content": json.dumps({
            "checks": [{"id": i, "passed": True} for i in range(240)],
            "order": n, "status": "resolved"})} for n in (42, 71)],
        {"role": "assistant", "content": "Both tickets are resolved. All checks passed."},
        {"role": "user", "content": "So we're good? Just say yes or no. No more tools."},
    ],
    "tools": turns("Call lookup for each of order numbers 42 and 71 using two separate calls now."),
    "cache": turns("Remember the ticket number 489. Ignore this padding." + " blue river" * 1200 +
                   " Return the ticket number only."),
}
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Find one order",
        "parameters": {"type": "object", "properties": {"order": {"type": "integer"}},
                       "required": ["order"], "additionalProperties": False}}}


# Independent reference. Never evaluate generated code.
COUNT = str(sum(d[0] != "0" and int(d[-1]) % 2 == 0 and sum(map(int, d)) % 3 == 0
                and sum(int(x) % 2 for x in d) == 2
                for d in itertools.permutations("0123456789", 5)))


def correct(case, answer, calls):
    s = answer.lower().strip().strip(".")
    if case == "tools":
        try:
            return (len(calls) == 2 and all(name == "lookup" for name, _ in calls.values())
                    and sorted([json.loads(a) for _, a in calls.values()], key=lambda x: x["order"])
                    == [{"order": 42}, {"order": 71}])
        except (ValueError, TypeError, KeyError):
            return False
    if calls:
        return False
    return {
        "constraint": s == COUNT,
        "followup": s == "yes" and not calls,
        "chat": "thursday" in s and "morning" in s,
        "explain": "heat" in s and any(w in s for w in ("conduct", "faster", "quick")),
        "arithmetic": bool(re.fullmatch(r"\$?194\.40?", s)),
        "research": "21" in s and bool(re.search(r"\bb\b", s)) and "unknown" in s,
        "coding": bool(re.fullmatch(r"(?:defunique\(xs\):return|return)?list\(dict\.fromkeys\(xs\)\)",
                                      re.sub(r"\s", "", answer.strip()))),
        "history": s == "lilac", "cache": s == "489",
    }[case]


def sample(client, alias, case, level, seed, limit):
    body = dict(model=alias, messages=CASES[case], stream=True, stream_options={"include_usage": True},
                temperature=0.6, seed=seed, max_tokens=limit)
    if level != "omitted":
        body["reasoning_effort"] = level
    if case == "tools":
        body.update(tools=[TOOL], tool_choice="required", parallel_tool_calls=True)
    if case == "followup":
        body["tools"] = [TOOL]
    first = visible = thought = action = last = end_thought = None
    calls = defaultdict(lambda: ["", ""])
    answer, usage, done, finish = [], {}, False, None
    mixed = False
    start = time.monotonic()
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        generation = response.headers.get("x-sparkstation-generation")
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            if not payload:
                continue
            obj = json.loads(payload)
            usage = obj.get("usage") or usage
            for choice in obj.get("choices") or []:
                d = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                now = time.monotonic() - start
                if d.get("reasoning_content") or d.get("reasoning"):
                    mixed |= bool(d.get("content"))
                    thought = thought or now
                    last = now
                if thought and (d.get("content") or d.get("tool_calls")):
                    end_thought = end_thought or now
                if d.get("content"):
                    answer.append(d["content"])
                    if d["content"].strip():
                        visible = visible or now
                    last = now
                for call in d.get("tool_calls") or []:
                    f = call.get("function") or {}
                    if f.get("name") or f.get("arguments"):
                        action = action or now
                        last = now
                    pair = calls[call.get("index", 0)]
                    pair[0] += f.get("name") or ""
                    pair[1] += f.get("arguments") or ""
                first = first or last
    total = time.monotonic() - start
    n = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return dict(generation=generation, first_s=first, visible_s=visible, tool_s=action,
                reasoning_s=(end_thought or last)-thought if thought else None,
                reasoning_tokens=reasoning, reasoning_seen=thought is not None,
                output_tokens=n, tok_s=(n-1)/(last-first) if n and first and last > first else None,
                elapsed_s=total, cached=cached, fresh=prompt-cached if None not in (prompt,cached) else None,
                done=done, mixed_delta=mixed, truncated=finish=="length", calls=len(calls),
                passed=done and not mixed and first is not None and finish == ("tool_calls" if case == "tools" else "stop")
                and correct(case, "".join(answer), calls),
                format_ok=(re.sub(r"\s", "", "".join(answer)) == "list(dict.fromkeys(xs))"
                           if case == "coding" else None))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["level"], r["case"]].append(r)
    for (level, case), samples in sorted(groups.items()):
        out = dict(level=level, case=case, n=len(samples), passed=sum(r["passed"] for r in samples),
                   streamed=sum(bool(r.get("done")) for r in samples),
                   thinking=sum(bool(r.get("reasoning_seen")) for r in samples),
                   truncated=sum(bool(r.get("truncated")) for r in samples),
                   mixed_delta=sum(bool(r.get("mixed_delta")) for r in samples))
        if case == "coding":
            out["exact_format"] = sum(bool(r.get("format_ok")) for r in samples)
        for key in ("first_s", "visible_s", "tool_s", "reasoning_tokens", "reasoning_s",
                    "tok_s", "elapsed_s", "cached", "fresh"):
            values = sorted(r[key] for r in samples if r.get(key) is not None)
            if values:
                out[key] = dict(median=round(median(values), 3), n=len(values),
                                p95=round(values[math.ceil(len(values)*.95)-1], 3))
        yield out


def contrast(rows, levels):
    """Pair by task and seed so task mix cannot create a misleading effort trend."""
    results = []
    by_key = {(r["level"], r["case"], r["rep"]): r for r in rows}
    for left, right in zip(levels, levels[1:]):
        changes = []
        for r in rows:
            if r["level"] != left:
                continue
            other = by_key.get((right, r["case"], r["rep"]), {})
            if (r.get("done") and other.get("done") and not r.get("truncated")
                    and not other.get("truncated") and r.get("reasoning_tokens") is not None
                    and other.get("reasoning_tokens") is not None):
                changes.append(other["reasoning_tokens"] - r["reasoning_tokens"])
        results.append(dict(left=left, right=right, pairs=len(changes),
                            increased=sum(n > 0 for n in changes), decreased=sum(n < 0 for n in changes),
                            median_token_change=median(changes) if changes else None))
    return results


def verify_numeric(run, info, level):
    """Compare TensorFold's non-stream echo with the advertised numeric control."""
    expected = info["reasoning"]["mappings"].get(level, {}).get("chat_template_kwargs", {}).get("reasoning_effort")
    if not info["reasoning"].get("numeric_range") or not str(expected).isdecimal():
        return None
    response = run.post("/v1/chat/completions", json=dict(model=info["alias"], reasoning_effort=level,
                        messages=turns("Reply only with 42."), temperature=0, max_tokens=128))
    response.raise_for_status()
    if response.headers.get("x-sparkstation-generation") != info["generation"]:
        raise RuntimeError("Generation changed")
    echo = (response.json().get("tensorfold") or {}).get("reasoning_effort")
    return str(echo) == str(expected) if echo is not None else None


def qualify(client, info, cases, levels, reps, limit):
    generation = info["generation"]
    rows = []
    with httpx.Client(base_url=client.base_url, trust_env=False, timeout=240,
                      headers={**client.headers, "x-sparkstation-if-generation": generation}) as run:
        verified = {level: verify_numeric(run, info, level) for level in levels}
        for i in range(reps):
            order = [(case, level) for case in cases for level in levels]
            random.Random(i).shuffle(order)
            for case, level in order:
                try:
                    result = sample(run, info["alias"], case, level, 1729+i, limit)
                    if result["generation"] != generation:
                        raise RuntimeError("Generation changed. Discard this run.")
                except (httpx.HTTPError, ValueError) as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status in (401, 403, 409, 503):
                        raise RuntimeError(f"Qualification interrupted (HTTP {status})") from None
                    result = dict(passed=False, error=type(exc).__name__, status=status)
                row = dict(case=case, level=level, rep=i, **result)
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows, verified


def main():
    from supervisor.config import settings
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--alias", default="default")
    p.add_argument("--levels", help="CSV, default discovered levels plus omitted")
    p.add_argument("--cases", default=",".join(CASES))
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--watch", action="store_true", help="Run on launch and each generation change")
    p.add_argument("--summary", type=Path, help="Write aggregate report as JSON")
    a = p.parse_args()
    cases = a.cases.split(",")
    if not set(cases) <= CASES.keys() or min(a.limit, a.reps) < 1:
        p.error("Invalid cases, limit or repetition count")
    last = None
    with httpx.Client(base_url=f"http://127.0.0.1:{a.port}", trust_env=False, timeout=10,
                      headers={"Authorization": "Bearer " + settings.gateway_console_key}) as client:
        while True:
            try:
                path = "/v1/models/" + quote(a.alias, safe="") + "/capabilities"
                info = client.get(path).raise_for_status().json()
                if info["generation"] != last:
                    levels = a.levels.split(",") if a.levels else ["omitted", *info["reasoning"]["levels"]]
                    rows, verified = qualify(client, info, cases, levels, a.reps, a.limit)
                    last = info["generation"]
                    off = [r for r in rows if r["level"] == "off"]
                    on = [r for r in rows if r["level"] not in ("off", "omitted")]
                    switched = (all(r.get("done") and not r.get("reasoning_seen")
                                    and not r.get("reasoning_tokens") for r in off)
                                and any(r.get("reasoning_seen") for r in on)) if off and on else None
                    report = dict(generation=last, model=info["model"], revision=info["revision"],
                                  limit=a.limit, off_on_contrast=switched, native_echo_matches=verified,
                                  paired=contrast(rows, [x for x in levels if x != "omitted"]),
                                  results=list(summarize(rows)))
                    if a.summary:
                        tmp = a.summary.with_suffix(a.summary.suffix + ".tmp")
                        tmp.write_text(json.dumps(report, indent=2) + "\n")
                        tmp.replace(a.summary)
                    else:
                        print(json.dumps(report), file=sys.stderr)
                    if not a.watch:
                        return int(switched is False or False in verified.values() or not all(r["passed"] for r in rows))
            except (httpx.HTTPError, RuntimeError) as exc:
                print("Qualification interrupted:", type(exc).__name__, file=sys.stderr)
                if not a.watch:
                    return 2
            time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
