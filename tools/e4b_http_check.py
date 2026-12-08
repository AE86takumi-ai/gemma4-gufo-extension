#!/usr/bin/env python3
"""Check greedy token parity between serial and batched E4B HTTP requests."""

import argparse
import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


PASSAGE = (
    "The history of computing is a long sequence of abstractions built on abstractions. "
    "Each layer hides the one below it, and each generation of engineers inherits a vocabulary "
    "that makes the previous layer look simple. Write a detailed essay about this process, with examples. "
)


def wait_ready(server, url):
    deadline = time.monotonic() + 45
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/ready", timeout=2) as response:
                if response.status == 200:
                    return
        except (TimeoutError, urllib.error.URLError):
            time.sleep(0.1)
    raise RuntimeError("Gufo did not become ready")


def check(url, depth, cohorts):
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    repeats, prompt_tokens = {"2k": (41, 2022), "12k": (243, 11920)}[depth]

    def complete(lane):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": f"Request {lane}. " + PASSAGE * repeats}],
            "cache_prompt": False,
            "temperature": 0,
            "max_tokens": 128,
            "logprobs": True,
        }
        request = urllib.request.Request(
            url + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        timings = result["timings"]
        choice = result["choices"][0]
        tokens = choice["logprobs"]["content"]
        if timings["prompt_n"] != prompt_tokens or timings.get("cache_n", 0):
            raise RuntimeError(f"lane {lane}: unexpected prompt/cache counts: {timings}")
        if len(tokens) != 128 or choice["finish_reason"] != "length":
            raise RuntimeError(f"lane {lane}: expected 128 generated tokens")
        return [(token["token"], token["bytes"]) for token in tokens]

    serial = [complete(lane) for lane in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for cohort in range(cohorts):
            batched = list(pool.map(complete, range(4)))
            for lane, (expected, actual) in enumerate(zip(serial, batched, strict=True)):
                for position, (left, right) in enumerate(zip(expected, actual, strict=True)):
                    if left != right:
                        raise RuntimeError(
                            f"cohort {cohort + 1}, lane {lane}, token {position}: "
                            f"serial {left!r}, batched {right!r}"
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--depth", choices=("2k", "12k"), default="2k")
    parser.add_argument("--cohorts", type=int, default=4)
    args = parser.parse_args()
    if args.cohorts < 1:
        parser.error("--cohorts must be positive")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(
            [str(args.gufo.resolve()), "serve", "llm", "-m", str(args.model),
             "--host", "127.0.0.1", "-p", str(port), "-j", "4", "-c", "16384",
             "--think", "off", "--log-level", "info"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_ready(server, url)
            check(url, args.depth, args.cohorts)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        log.seek(0)
        if b"batch_width=4" not in log.read():
            raise RuntimeError("no request reported a width-four decode batch")
    print(f"{args.depth}: four serial references match {args.cohorts} batched cohorts")


if __name__ == "__main__":
    main()
