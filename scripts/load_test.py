"""Simultaneous users against a running SmartLiva. python3 scripts/load_test.py [address] [rounds]

One user = what the screen does for one image: /analyze, then the readers at the same time.
"""

import io
import itertools
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SCAN = Image.open(Path(__file__).resolve().parent.parent / "frontend/public/scans/drawn-lesion.jpg").convert("RGB")
count = itertools.count()


def new_scan() -> bytes:
    """A different image each time, or the app would reuse the organ check and outline of the last one."""
    img, n = SCAN.copy(), next(count)
    img.paste((255, 255, 255), (n * 16 % (img.width - 16), img.height // 2 + n * 16 // (img.width - 16) * 16, n * 16 % (img.width - 16) + 16, img.height // 2 + n * 16 // (img.width - 16) * 16 + 16))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def one_image(client: httpx.Client) -> tuple[float, list[int]]:
    scan = new_scan()
    t0 = time.perf_counter()
    codes = [client.post("/analyze", files={"image": ("x.png", scan)}).status_code]
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(
            lambda a: client.post(f"/api/v1/agents/{a}", files={"file": ("x.png", scan)}, data={"history_json": '{"endemic_area": true}'}),
            ("lesion", "steatosis", "fluke"),
        ):
            codes.append(r.status_code)
    return time.perf_counter() - t0, codes


with httpx.Client(base_url=URL, timeout=120, limits=httpx.Limits(max_connections=64)) as client:
    one_image(client)  # warm up
    for users in (1, 2, 4, 8):
        with ThreadPoolExecutor(users) as pool:
            done = list(pool.map(lambda _: one_image(client), range(users * ROUNDS)))
        seconds = [s for s, _ in done]
        failed = sum(c != 200 for _, codes in done for c in codes)
        print(f"{users} users: {len(done)} images, median {statistics.median(seconds):.1f} s, slowest {max(seconds):.1f} s, failed requests {failed}", flush=True)
    print("still healthy:", client.get("/health").json()["ok"])
