# Online deployment guide

This guide prepares the existing BTXRD Fold-1 research application for deployment. It does not deploy anything, publish checkpoints, or change model behavior. The service remains a research prototype and must not be used for diagnosis.

## Recommended architecture

Use two services:

1. **Vercel:** build and host only `frontend/`.
2. **Access-controlled Docker inference service:** run the FastAPI application, CPU PyTorch/Ultralytics, and the three approved Fold-1 checkpoints.

The browser calls the same-origin Next.js route `/api/inference`. That route forwards requests to FastAPI and adds a server-only bearer token. Wilfred receives only the Vercel URL and never receives Python, checkpoints, or the backend token.

```text
Wilfred's browser (HTTPS)
        |
        v
Vercel Next.js frontend + /api/inference proxy
        |  server-only bearer token
        v
Token-protected Docker FastAPI service
        |
        +-- YOLOv8n-seg detector
        +-- relational segmentation head
        +-- binary normal/tumour classifier
```

The application does not persist uploaded images. Multipart parsing can spool large requests to temporary disk; upload handles are closed after each request. FastAPI bounds the request, validates JPEG/PNG type and decode, and returns `Cache-Control: no-store`. Platform request logs must not capture bodies.

## Why not Vercel-only

Vercel does support FastAPI in its Python runtime, so a single-provider deployment is technically possible. It is not the recommended first deployment for this workload:

- Python bundles are normally limited to 500 MB uncompressed. The large-functions beta raises this to 5 GB, but must be enabled and uses Fluid compute. Python has no automatic tree-shaking. The local CUDA-enabled PyTorch environment is roughly 2.7 GB before the rest of the stack; even a CPU-only build remains a large cold-start dependency. See [Vercel Python runtime](https://vercel.com/docs/functions/runtimes/python) and [Vercel function limits](https://vercel.com/docs/functions/limitations).
- Hobby functions have 2 GB RAM and 1 vCPU; Pro/Enterprise can be configured to 4 GB and 2 vCPU. Model loading plus 512-pixel detector/head inference needs measurement in the target runtime and is a poor fit for the smallest tier.
- Requests are limited to 4.5 MB by default. The 20 MiB public-beta limit requires Fluid compute, a 4 GB Performance function on Pro/Enterprise, and `VERCEL_SUPPORT_LARGE_REQUEST_BODY=1`.
- There is no GPU in the standard Vercel function configuration. Cold model loading and CPU inference can approach user-visible timeouts.

The separate container is more predictable, can retain a warm model, and can move from CPU to GPU without changing the frontend or research checkpoints.

## Files used for deployment

- `frontend/app/api/inference/health/route.ts`: same-origin health proxy.
- `frontend/app/api/inference/analyze/route.ts`: bounded upload proxy.
- `frontend/lib/backend-proxy.ts`: server-only backend URL/token handling.
- `frontend/.env.example`: local and hosted variable examples.
- `deploy/backend/Dockerfile`: inference-only Linux container.
- `deploy/backend/requirements.inference.txt`: runtime dependencies only.
- `deploy/backend/checkpoints.json`: approved checkpoint hashes, not weights.
- `deploy/backend/fetch_models.py`: private model-repository download and hash verification.
- `deploy/backend/start.py`: one-worker startup after checkpoint verification.
- `.dockerignore`: excludes datasets, outputs, checkpoints, environments, tests, and frontend build artifacts.

## Checkpoint strategy

Do not put model files in Git or a public container image. Confirm redistribution permission first.

The approved deployment filenames and SHA-256 values are:

| File in `/models` | Purpose | Size (approx.) | SHA-256 |
|---|---|---:|---|
| `detector.pt` | Fold-1 YOLOv8n-seg detector | 6.45 MiB | `9833768c047a9afdeb29ce7dfbca808a453e8553ae69f9fc5032a81ab9f9654f` |
| `relational_head.pt` | Fold-1 relational head | 12.73 MiB | `bcde0bee08c69afbf8c8d73ec8a6e5c7a82ec7e63526a5f61ef95fcec2663981` |
| `classifier.pt` | Fold-1 binary classifier | 0.07 MiB | `0aa59f4aa538f995435b61435406d6e79b2c6abb6bf9fc3cb108b75985168c3f` |

Use either:

- a read-only `/models` volume populated outside the image; or
- a **private** Hugging Face model repository with exactly these three filenames. Set `MODEL_REPOSITORY`, set the required `MODEL_REVISION` to its immutable 40-character commit SHA, and store a read-only `HF_TOKEN` as a backend secret. Branch names such as `main` are rejected.

Startup fails closed if a file is absent or its hash differs. No dataset is downloaded by the deployment code.

## Local container verification

From the repository root, after copying the approved checkpoints to a separate `deploy-models/` directory using the filenames above:

```powershell
docker build -f deploy/backend/Dockerfile -t btxrd-inference .
$env:BTXRD_API_TOKEN = '<generate-a-long-random-secret>'
docker run --rm -p 7860:7860 `
  -e API_ACCESS_TOKEN=$env:BTXRD_API_TOKEN `
  -e FRONTEND_ORIGINS=http://127.0.0.1:3000 `
  -v "${PWD}/deploy-models:/models:ro" `
  btxrd-inference
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:7860/health -Headers @{Authorization="Bearer $env:BTXRD_API_TOKEN"}
```

The container uses one worker because each worker would duplicate all models. The default is CPU. On a CUDA host, use a CUDA-compatible base image/runtime and set `MODEL_DEVICE=cuda:0`; do not change checkpoint files or inference thresholds.

## Host the backend

### Hugging Face Docker Space (simplest container option)

1. Confirm the checkpoint licence/redistribution decision.
2. Create a Docker Space that Vercel can reach over HTTPS. For the supplied proxy, the simplest configuration is a public Space endpoint protected by the application's `API_ACCESS_TOKEN`; the checkpoint repository remains private. A Hugging Face **private** Space is not directly usable with this adapter because the platform itself requires HF authentication before FastAPI receives the request. Use a provider with private networking or add and test a separate HF platform-auth header flow before choosing that mode.
3. Current documentation lists CPU Basic as 2 vCPU/16 GB RAM with no hourly hardware charge, although creating compute Spaces requires a paid account plan; free hardware sleeps when idle. A T4 Small is currently listed at USD 0.40/hour. Check the live price before enabling it: [Spaces hardware and lifecycle](https://huggingface.co/docs/hub/spaces-overview).
4. Create a clean deployment repository containing only the files included by this Docker build context. Put the contents of `deploy/backend/Dockerfile` at the Space repository root as `Dockerfile` and `deploy/backend/SPACE_README.md` as `README.md`. Do not add `data/`, `outputs/`, `runs/`, screenshots, or local environment files.
5. Add backend variables:
   - `MODEL_REPOSITORY=<private-owner/private-model-repo>`
   - `MODEL_REVISION=<40-character-model-repo-commit>` (required for repository downloads)
   - `MODEL_DEVICE=cpu` for CPU hardware or `cuda:0` for compatible GPU hardware
   - `FRONTEND_ORIGINS=https://<vercel-project>.vercel.app`
   - `ENABLE_API_DOCS=false`
   - `RATE_LIMIT_REQUESTS=30`
   - `RATE_LIMIT_WINDOW_SECONDS=60`
6. Add secrets (never ordinary public variables):
   - `HF_TOKEN=<read-only token for the private model repo>`
   - `API_ACCESS_TOKEN=<long independent random value>`
7. Wait for `/health` (called with the bearer token) to report all three stages ready. CPU cold start and inference latency must be measured before the presentation. Sleeping free hardware will add a cold-start delay.

The in-process rate limit is a basic single-container guard, not a distributed abuse-prevention service. Also use Vercel Deployment Protection for the team-facing site and platform firewall/rate-limiting controls where available. Do not assume an unlisted backend URL is private.

### Modal alternative

Modal can scale containers to zero and bills CPU, RAM, GPU, storage and egress by use; its published pricing states no idle compute charge. It can be cheaper for infrequent demonstrations, but it needs a Modal-specific function/volume wrapper rather than directly hosting this generic Docker service. See [Modal pricing](https://modal.com/pricing). Use it only after a separate adapter and cold-start test are approved.

## Configure Vercel

1. Import the Git repository into Vercel; do not deploy directly from a dirty local tree.
2. Set **Root Directory** to `frontend`.
3. Framework preset: Next.js. Build command: `npm run build`. Install command: `npm ci`. Output settings: leave as Next.js defaults.
4. Set these variables for Preview and Production:
   - `NEXT_PUBLIC_API_URL=/api/inference` — public, contains no secret.
   - `BACKEND_API_URL=https://<backend-host>` — server-only.
   - `BACKEND_API_TOKEN=<same value as API_ACCESS_TOKEN>` — encrypted server-only secret.
   - `BACKEND_TIMEOUT_MS=300000` — server-only optional timeout.
5. Do **not** prefix the token or model-repository token with `NEXT_PUBLIC_`.
6. Deploy a Preview first. Verify `/api/inference/health`, then one de-identified permitted image, then Production.

**Required release configuration for 10 MiB uploads:** select Pro/Enterprise, enable Fluid compute, choose Performance (4 GB) function memory, set `VERCEL_SUPPORT_LARGE_REQUEST_BODY=1` in both Preview and Production, then redeploy. This raises the platform request limit to 20 MiB, leaving room for multipart overhead. Application code still enforces 10 MiB per image and 10 MiB + 64 KiB per multipart request. The proxy reads the incoming stream with a size bound and keeps the backend credential on the server. Hobby/default 4.5 MB mode does not meet the release requirement; do not present it as supporting 10 MB. No direct-browser credential workaround is included. See [current Vercel limits](https://vercel.com/docs/functions/limitations).

The `NEXT_PUBLIC_API_URL` value is embedded at build time. Changing it requires a rebuild. `/health` returns stage readiness in JSON; the container healthcheck requires detector, relational head and classifier all ready. The container entry point requires `API_ACCESS_TOKEN` before starting. Local `python -m api` retains its existing optional-token behavior.

## Give Wilfred access

For a team-only demonstration:

1. Enable Vercel Deployment Protection or share only a protected Production deployment with Wilfred's Vercel account.
2. Keep the inference backend private to the proxy where the hosting platform permits it; otherwise require `API_ACCESS_TOKEN` and platform-level controls.
3. Send Wilfred the protected Vercel HTTPS URL and access instructions only. Do not send tokens, model files, repository access, or patient images.
4. Ask him to use only permitted, de-identified JPEG/PNG X-rays below the effective upload limit.
5. Confirm the UI still shows the research/non-diagnostic warnings.
6. After the demonstration, pause the paid backend or scale it to zero and rotate/revoke tokens if they were shared with any deployment operator.

## Local development remains unchanged

With `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`, the browser calls local FastAPI directly. Start the existing services as before:

```powershell
.venv\Scripts\python.exe -m api
Set-Location frontend
npm run dev
```

If `API_ACCESS_TOKEN` is set locally, direct browser mode cannot safely hold it. Use the Next proxy locally instead: set `NEXT_PUBLIC_API_URL=/api/inference`, `BACKEND_API_URL=http://127.0.0.1:8000`, and `BACKEND_API_TOKEN` in `frontend/.env.local`.

## Operational limitations

- This is a single Fold-1 model, not the five-fold ensemble or a clinically validated system.
- Classification is binary normal/tumour and cannot label benign versus malignant.
- The classifier score is uncalibrated; masks and boxes are experimental.
- No detection does not prove absence of tumour.
- CPU inference may be slow. Only a measured target-host test can establish latency and memory.
- The application serializes inference per container. Concurrent requests may receive a busy response or queue at the platform.
- Neither this repository nor this guide establishes HIPAA/GDPR compliance. Use only appropriately authorized and de-identified research images.
- A health response proves model loading, not model accuracy or clinical correctness.

## Deployment acceptance checklist

- [ ] Checkpoint redistribution and hosting permission recorded.
- [ ] Backend image built from a clean commit and scanned.
- [ ] All checkpoint hashes match `checkpoints.json`.
- [ ] Backend is HTTPS and token-protected; docs are disabled.
- [ ] Exact Vercel production origin configured.
- [ ] No secrets use `NEXT_PUBLIC_`.
- [ ] No raw dataset/checkpoints/screenshots are in Git or the public container.
- [ ] Health, one genuine de-identified inference, overlay/download, downtime error, and consecutive requests tested.
- [ ] CPU/GPU latency, peak memory, cold start, and monthly budget recorded on the actual host.
- [ ] Research-only warnings remain visible.
