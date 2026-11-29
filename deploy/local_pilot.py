"""Start the authenticated CPU pilot on loopback; never start a tunnel.

The token is generated locally on first startup and never printed. A separate
explicitly approved operation must copy it to Vercel's server-side secret.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / 'deploy/pilot-local/credentials.json'


def token() -> str:
    if TOKEN_FILE.exists():
        return json.loads(TOKEN_FILE.read_text(encoding='utf-8'))['api_token']
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(48)
    with TOKEN_FILE.open('x', encoding='utf-8') as handle:
        json.dump({'api_token': value}, handle)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8001)
    args = parser.parse_args()
    import psutil
    available = psutil.virtual_memory().available / 2**30
    if available < 4:
        raise SystemExit(f'Pilot not started: {available:.2f} GiB available RAM; free at least 4 GiB first.')
    os.environ.update({
        'MODEL_MODE': 'btxrd_fold1', 'MODEL_DEVICE': 'cpu',
        'DETECTOR_CONF': '0.025', 'MAX_UPLOAD_BYTES': '4194304',
        'ENABLE_SEGMENTATION': 'true', 'ENABLE_CLASSIFICATION': 'true',
        'ENABLE_API_DOCS': 'false', 'FRONTEND_ORIGINS': '',
        'API_ACCESS_TOKEN': token(), 'RATE_LIMIT_REQUESTS': '10',
        'RATE_LIMIT_WINDOW_SECONDS': '60',
    })
    import uvicorn
    uvicorn.run('api.main:app', host='127.0.0.1', port=args.port, workers=1, access_log=False)


if __name__ == '__main__':
    main()
