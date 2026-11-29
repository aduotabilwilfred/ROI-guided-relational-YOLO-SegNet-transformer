# Manual deployment release

Prepared on `feature/btxrd-segmentation`. Nothing is staged, committed, pushed or deployed by this task. Use this checklist with `ONLINE_DEPLOYMENT_GUIDE.md`.

## Review and commit scope

The current uncommitted inference integration is required for the full three-model release. Include these reviewed files together:

```text
api/config.py
api/inference.py
api/main.py
api/schemas.py
api/tests/test_api.py
api/tests/test_btxrd_research_mode.py
api/tests/test_deployment.py
frontend/.env.example
frontend/app/globals.css
frontend/components/results-panel.tsx
frontend/components/workstation.tsx
frontend/components/uploader.tsx
frontend/lib/types.ts
frontend/lib/backend-proxy.ts
frontend/lib/upload-limit.ts
frontend/tests/deployment.test.cjs
frontend/app/api/inference/health/route.ts
frontend/app/api/inference/analyze/route.ts
.gitignore
.dockerignore
deploy/__init__.py
deploy/export_backend.py
deploy/export_pilot.py
deploy/local_pilot.py
deploy/backend/__init__.py
deploy/backend/Dockerfile
deploy/backend/SPACE_README.md
deploy/backend/checkpoints.json
deploy/backend/fetch_models.py
deploy/backend/healthcheck.py
deploy/backend/requirements.inference.txt
deploy/backend/start.py
docs/BTXRD_WEB_INTEGRATION_20261031.md
docs/ONLINE_DEPLOYMENT_GUIDE.md
docs/DEPLOYMENT_RELEASE.md
docs/WILFRED_PILOT.md
```

Do not use `git add .`. Leave the pre-existing generated `frontend/next-env.d.ts` change outside this release. There are no unstaged training-script changes in the audited tree. Existing tracked source modules under `src/` are dependencies and are already part of Git; do not remove them. No raw data, experiment outputs, checkpoint, model cache or local environment file belongs in the release commit.

Manually stage the paths above, inspect `git diff --cached --check` and `git diff --cached --stat`, then commit and push the reviewed release branch when ready. These commands have not been executed.

## 1. Produce the backend context from the reviewed commit

The context has already been generated in this workspace. Verify it without overwriting:

```powershell
.venv\Scripts\python.exe -B -m deploy.export_backend --output deploy/release-context --verify
```

On a fresh checkout of the reviewed commit, generate it from the repository root:

```powershell
.venv\Scripts\python.exe -B -m deploy.export_backend --output deploy/release-context
```

This exports only explicit Docker `COPY` sources, a root Dockerfile, a Hugging Face README and a SHA-256 source manifest. It refuses existing destinations. `deploy/release-context/` is ignored by the research Git repository. Review `release-manifest.json` before sending the context to any hosting build. Do not upload the whole research repository to the backend host.

The runtime source context is deterministic for the same source bytes. Direct model/runtime dependencies are pinned, except the new Hugging Face downloader's major-version range. Transitive wheels and the base-image tag still resolve at build time. For an immutable production release, retain the successful Linux build's image digest and resolved package list and deploy that digest; a fully hash-locked Linux dependency environment cannot be certified on this Docker-less Windows machine.

## 2. Prepare checkpoint storage manually

After confirming hosting/redistribution approval, create a private Hugging Face **model** repository. Upload only these existing files with these destination names:

| Existing source | Destination |
|---|---|
| `runs/btxrd_v1_fold1_detector_30ep_20261025/fold_1/weights/best.pt` | `detector.pt` |
| `runs/btxrd_v1_relational_fold1_3ep_20261025/weights/best.pt` | `relational_head.pt` |
| `runs/btxrd_v1_classifier_fold1_20ep_20261031/weights/best.pt` | `classifier.pt` |

Copy its resulting 40-character commit SHA. Generate a token with read access only to that private repository. No approved remote repository URL, private visibility, actual revision, download permission or licence approval has been verified in this workspace. The loader mechanism is tested; remote acquisition remains an operator acceptance check. The hashes in `deploy/backend/checkpoints.json` must match after download; never bypass them.

## 3. Create the backend service

Create a Hugging Face Docker Space (or another Linux amd64 Docker host), using only the exported context as its repository. The root README sets port 7860. For this adapter the HTTPS endpoint must be reachable by Vercel; application Bearer authentication protects it. A private HF Space has an additional platform-auth layer not implemented here. The private model repository remains private regardless of Space visibility.

Choose CPU hardware first; do not select GPU hardware with the supplied CPU-only image. One process owns all models. Set the variables and secrets below before starting the container. On Linux build completion, require all three `/health` stages ready, verify unauthenticated requests return 401, and verify `/docs` and `/openapi.json` are disabled with valid authentication. Save the image digest and resolved dependency list from the successful build.

## 4. Configure and deploy Vercel

For the newly requested no-paid-services pilot, use `WILFRED_PILOT.md` instead of the 10 MiB configuration below. That pilot uses a local authenticated CPU backend and a 4 MiB image limit on Vercel Hobby. The 10 MiB Docker release remains a separate future option.

Import the reviewed frontend release from Git. Root Directory: `frontend`; framework: Next.js; install: `npm ci`; build: `npm run build`; output: default.

The full 10 MiB requirement needs **Pro/Enterprise + Fluid compute + Performance (4 GB) + `VERCEL_SUPPORT_LARGE_REQUEST_BODY=1`**, followed by redeployment. These platform selections are manual and may cost money. Do not deploy a default 4.5 MB configuration as meeting the requirement.

In Settings > Deployment Protection, choose **Vercel Authentication** with scope **All Deployments**, which includes the production domain (Standard Protection excludes production domains). Invite Wilfred's Vercel account or use the platform's approved share-access mechanism. Confirm an unauthenticated browser cannot call the proxy; the backend token alone does not authenticate frontend users. See [Vercel protection scopes](https://vercel.com/docs/deployment-protection).

Deploy Preview first with the values below. After validation, deploy Production, update the backend's exact frontend origins, and repeat the checks on the final HTTPS domain.

## Exact environment settings

| Location | Name | Placeholder/value |
|---|---|---|
| Vercel Preview + Production | `NEXT_PUBLIC_API_URL` | `/api/inference` (public, build time) |
| Vercel Preview + Production secret | `BACKEND_API_TOKEN` | `<long-random-api-token>` |
| Vercel Preview + Production | `BACKEND_API_URL` | `https://<space-host>.hf.space` |
| Vercel Preview + Production | `BACKEND_TIMEOUT_MS` | `300000` |
| Vercel Preview + Production | `VERCEL_SUPPORT_LARGE_REQUEST_BODY` | `1` |
| Backend variable | `MODEL_REPOSITORY` | `<owner>/<private-model-repository>` |
| Backend variable | `MODEL_REVISION` | `<immutable-40-character-commit-sha>` |
| Backend secret | `HF_TOKEN` | `<read-only-private-repository-token>` |
| Backend secret | `API_ACCESS_TOKEN` | `<same-long-random-api-token-as-vercel>` |
| Backend variable | `FRONTEND_ORIGINS` | `https://<production>.vercel.app,https://<approved-preview>.vercel.app` |
| Backend variable | `MODEL_DEVICE` | `cpu` |
| Backend variable | `ENABLE_API_DOCS` | `false` |
| Backend variable | `RATE_LIMIT_REQUESTS` | `30` |
| Backend variable | `RATE_LIMIT_WINDOW_SECONDS` | `60` |

Container defaults already supply `MODEL_DIR=/models`, `MODEL_MODE=btxrd_fold1`, `DETECTOR_CONF=0.025`, `PORT=7860`, segmentation/classification enabled. Hosted startup selects the three verified paths under `/models`. `FORWARDED_ALLOW_IPS` must only include the hosting provider's trusted proxy addresses if per-client rate attribution is needed; do not accept arbitrary forwarded client headers. With a Next proxy, the backend limit may count all team users together. CORS restricts browser origins, not server-to-server access; Bearer authentication is required independently.

## 5. Online acceptance, in order

1. Backend `/health` with Bearer token: all three stages ready and hashes match the manifest. Without token: 401.
2. Protected Vercel `/api/inference/health`: same three stages and hashes, `model_configuration=btxrd_fold1`. Check that neither token appears in browser source, client bundles, responses or logs.
3. Use one permitted de-identified prior example (see `BTXRD_WEB_INTEGRATION_20261031.md`). Confirm real ROI count/confidences, binary score, mask, original-coordinate dimensions, overlay, opacity, comparison and both downloads. CPU output may differ slightly from CUDA numerical results.
4. Repeat the image, then a second image without restarting. Compare outputs and record latency and backend memory. A classifier output is an uncalibrated normal/tumour research score.
5. Upload a valid JPEG/PNG larger than 4.5 MB and at most 10 MiB. Confirm it reaches FastAPI successfully. Above 10 MiB must return 413; malformed/unsupported images must fail cleanly. Do not pad a real patient's image merely for this test; use an authorized non-identifying test file.
6. Stop/pause only the newly deployed test backend and confirm clear UI failure, then reconnect. Confirm an uninvited browser cannot invoke the Vercel proxy. Check no image was persisted to app storage.
7. Record host cold-start time, inference latency, peak RAM and build image digest. Send Wilfred only the protected HTTPS frontend URL and sign-in instructions. No cloning, checkpoint downloads or Python setup is needed on his machine.

## Local checks and outstanding validation

The implementation includes classification (`256 -> 64 -> 1`, sigmoid), genuine frozen checkpoint loading and paired detector/head hashes. Startup runs the combined pipeline. API responses include `classifier` status and `classification_available`/`classification` result; frontend renders the label and score separately from ROI confidence. Prior documented real inference covered three images; current API tests cover classification and optional-stage failure handling.

Docker is unavailable locally. Linux dependency resolution/build, missing shared libraries, the deployed download permissions, CPU memory/latency, cold starts, 10 MiB Vercel ingress, access protection and real online end-to-end inference must be checked on the target host before declaring the deployment operational. No cloud validation has yet occurred.

Verified for this release preparation:

- `python -B -m unittest discover -s api/tests -v`: 38 passed (no training epoch).
- `node --test tests/deployment.test.cjs` from `frontend/`: 4 passed. Uses explicit upstream doubles, not a claim of online model inference.
- `npm run typecheck`: passed.
- Production `npm run build` with `NEXT_PUBLIC_API_URL=/api/inference`: passed.
- All three local frozen checkpoint SHA-256 values match the deployment manifest. Head and classifier strict CPU loads, finite state tensors and paired checkpoint provenance passed. Detector bytes match its previously verified checkpoint exactly.
- `git diff --check`: passed. Git index remained empty. Existing generated `frontend/next-env.d.ts` change preserved.
