from __future__ import annotations

import json
import os
from urllib.request import Request, urlopen


headers: dict[str, str] = {}
if token := os.getenv("API_ACCESS_TOKEN"):
    headers["Authorization"] = f"Bearer {token}"
request = Request(f"http://127.0.0.1:{os.getenv('PORT', '7860')}/health", headers=headers)
with urlopen(request, timeout=10) as response:
    payload = json.load(response)
if response.status != 200 or not all(payload.get(stage, {}).get("ready") for stage in ("detector", "relational", "classifier")):
    raise SystemExit(1)
