#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Issue four distinct requests together, including one tool call and one image."""

import argparse
import base64
import json
import struct
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

COLORS = {
    "red": bytes((255, 0, 0)),
    "blue": bytes((0, 0, 255)),
    "green": bytes((0, 128, 0)),
    "yellow": bytes((255, 255, 0)),
}


def color_png(color: str) -> str:
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\0" + COLORS[color] * 224) * 224)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8082")
    parser.add_argument("--model", default="glimmer")
    parser.add_argument(
        "--repeat-images",
        action="store_true",
        help="Repeat the same image and alternate colors to check prefix reuse",
    )
    args = parser.parse_args()
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }

    def image_case(color):
        prompt = [
            {
                "type": "text",
                "text": "What is the dominant color of this image? Answer with its color.",
            },
            {"type": "image_url", "image_url": {"url": color_png(color)}},
        ]
        return "image", prompt, color

    scenarios = [
        ("math", "What is 15 percent of 240? Give the answer in one sentence.", "36"),
        ("capital", "What is the capital of France? Reply in one word.", "Paris"),
        ("tool", "Use get_weather to look up the weather in Paris.", None),
        image_case("red"),
    ]

    def check(scenario):
        name, prompt, expected = scenario
        payload = dict(
            model=args.model,
            messages=[dict(role="user", content=prompt)],
            max_tokens=1024,
            temperature=0,
            top_p=1,
            stream=False,
            chat_template_kwargs={"reasoning_strength": "low", "reasoning_effort": "low"},
        )
        if name == "tool":
            payload.update(tools=[tool], tool_choice="auto")
        req = urllib.request.Request(
            args.base.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                choice = json.load(response)["choices"][0]
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{name} HTTP {exc.code} {exc.read(512)!r}") from exc
        message = choice["message"]
        if name == "tool":
            calls = message.get("tool_calls") or []
            valid = choice["finish_reason"] == "tool_calls" and any(
                call["function"]["name"] == "get_weather"
                and json.loads(call["function"]["arguments"]).get("city") == "Paris"
                for call in calls
            )
            output = calls
        else:
            output = message.get("content") or ""
            valid = choice["finish_reason"] == "stop" and expected.lower() in output.lower()
        return name, valid, str(output)[:240]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, scenarios))
    if args.repeat_images:
        for color in ("red", "blue", "green", "red", "yellow", "blue"):
            _, valid, result = check(image_case(color))
            results.append((f"image-{color}", valid, result))
    for name, valid, output in results:
        print(name, "PASS" if valid else "FAIL", output, flush=True)
    if not all(valid for _, valid, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
