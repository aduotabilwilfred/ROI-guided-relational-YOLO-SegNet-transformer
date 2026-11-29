# Wilfred's low-cost pilot

## Current state and approval gates

The original workspace remains on `feature/btxrd-segmentation`. Origin is `https://github.com/aduotabilwilfred/ROI-guided-relational-YOLO-SegNet-transformer.git`, a public repository. This branch has no upstream and no same-named remote branch was found. Its existing history contains tracked research summaries under `outputs/`; pushing it would publish those as well as the deployment changes. The user approved preparing a separate source-only `deploy/wilfred-pilot` release in ignored `deploy/pilot-release/`. That checkout has independent source-only history and points to the same remote. First push still requires approval. Do not push the research branch to bypass this decision.

The saved Git credential query returned no usable credential for this repository. Authenticate through Git Credential Manager's browser/device flow with an account Wilfred has granted write permission:

```powershell
git credential-manager github login --device
```

Do not paste a token into chat. Vercel CLI 68.0.0 was obtained successfully; `vercel whoami` reported logged out. Use `npx vercel@68.0.0 login` to complete the official browser login, then check `npx vercel@68.0.0 whoami`. A login flow was initiated during preparation; if its device link has expired, run login again.

No backend or tunnel is running, no checkpoint has been uploaded, and no Vercel project has been deployed. First push and public tunnel exposure require separate explicit approvals. Keep all paid plans and automatic upgrades disabled.

## Pilot settings

The pilot accepts JPEG/PNG images up to **4 MiB (4,194,304 bytes)**, plus at most 64 KiB multipart overhead in the proxy. This is below Vercel's default 4.5 MB request limit. UI selection, health reporting, streamed proxy validation and local backend enforce the limit. The ordinary local application's unset default remains 10 MiB. See [Vercel limits](https://vercel.com/docs/functions/limitations).

Vercel Hobby Preview and Production:

```text
NEXT_PUBLIC_API_URL=/api/inference
NEXT_PUBLIC_MAX_UPLOAD_BYTES=4194304
BACKEND_API_URL=https://<temporary-host>.trycloudflare.com
BACKEND_API_TOKEN=<server-only token matching local backend>
BACKEND_TIMEOUT_MS=300000
```

Do not set `VERCEL_SUPPORT_LARGE_REQUEST_BODY` and do not upgrade memory/plan. The two `NEXT_PUBLIC_` values contain no secrets and require rebuilding when changed. The backend URL/token remain server-only.

## Start the protected local backend

Free at least 4 GiB physical RAM first; the initial check found only about 1.8 GiB available, so the CPU model startup was deferred. Do not kill unrelated processes. Save work and close unneeded applications manually. Start from the research repository root:

```powershell
.venv\Scripts\python.exe -B -m deploy.local_pilot --port 8001
```

The launcher checks available RAM, uses CPU and the existing frozen Fold-1 detector/head/classifier, disables API docs and access logs, restricts binding to `127.0.0.1`, enables a 4 MiB upload cap and requires a random bearer token. The token is created only at first launch in ignored `deploy/pilot-local/credentials.json`; it is never printed. Keep that file private. Token transfer to Vercel must occur through a server-only secret input, never a `NEXT_PUBLIC_` variable, command history or Git.

Before exposure, verify authenticated `/health` says all three components are ready with the approved hashes; without authorization expect 401. Verify `/docs` is disabled with valid auth and run one previously approved de-identified sample. CPU startup/latency have not yet been reverified for this pilot. The local app still allows detector-only fallback, but do not declare the full pilot ready unless the head and classifier also load.

## Open the tunnel only after approval

`cloudflared` was not found on PATH. Install the official Cloudflare client if needed, for example `winget install --id Cloudflare.cloudflared -e`, and verify `cloudflared --version`.

After explicit exposure approval and successful local authentication/inference checks:

```powershell
cloudflared tunnel --url http://127.0.0.1:8001 --no-autoupdate
```

Expose only this port. Do not point at port 3000, the old development backend or a general filesystem server. The HTTPS URL is public, while every backend route requires the bearer token. Verify unauthenticated health returns 401 through the tunnel. Do not use Quick Tunnel email-login gating for this backend: the Vercel server proxy is a non-interactive client. See [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).

Quick Tunnel hostnames change each restart and have no uptime guarantee. Ctrl+C in the tunnel terminal immediately ends its exposure; Ctrl+C in the backend terminal stops inference. Keep the laptop awake, online and both processes running for Wilfred's session. Keep the token unchanged across normal restarts; rotate only if necessary, updating Vercel at the same time.

## Deploy and protect the frontend

Use the reviewed source-only release after first-publication approval. Create a Vercel **Hobby** project from that repository/branch, root `frontend`, framework Next.js, install `npm ci`, build `npm run build`. Add the settings above to Preview and Production before building. Do not upload the research checkout via an unrestricted CLI deployment: `.gitignore` alone does not guarantee exclusion of ignored local artifacts from all hosting upload paths.

Before sharing or attaching working inference credentials, use Settings > Deployment Protection > **Vercel Authentication** > **All Deployments**. Standard Protection excludes production domains. Check the current account's available protected sharing/invitation options for Wilfred; do not buy a team seat or plan. If a free authenticated share/invitation is unavailable, stop and present the actual account options. See [Vercel protection](https://vercel.com/docs/deployment-protection).

Confirm an unauthenticated browser cannot access either the site or `/api/inference/health`. The backend token does not authenticate visitors to the frontend; an unrestricted proxy would grant public inference access.

When the tunnel URL changes, update `BACKEND_API_URL` for Preview/Production and redeploy. The current proxy streams the returned JSON without caching and displays service errors if the backend is offline. For subsequent frontend updates, commit only reviewed source files and push the dedicated deployment branch; Vercel can rebuild that branch. Never force-push or merge research branches automatically.

## Online verification

Use only the previously approved de-identified examples documented in `BTXRD_WEB_INTEGRATION_20261031.md`. `data/raw/BTXRD_official_v1/BTXRD/images/IMG000207.jpeg` is one such existing example; do not add it to Git or the deployment package.

1. Verify backend unauthorized 401 and authenticated all-stage readiness through HTTPS.
2. Verify protected Vercel same-origin health and matching model hashes.
3. Upload the approved image; confirm actual ROI predictions, relational mask and binary classification. Check original-coordinate overlay alignment, opacity, comparison and downloads.
4. Repeat the request and a second approved image without a service restart. Record outputs and latency; do not claim cloud tests passed until executed.
5. Verify files over 4 MiB are rejected and malformed/unsupported input is handled cleanly.
6. Stop only the pilot backend briefly, check a clear failure/reconnect state, then restart. Verify uninvited access remains blocked.

## Costs, maintenance and later migration

No paid infrastructure is required for the intended Hobby/Quick Tunnel pilot, subject to current free-plan limits and sharing options. Laptop electricity and bandwidth remain local costs. A random tunnel URL, laptop sleep, network interruptions and CPU latency make this a supervised demonstration, not a permanent service.

For permanent hosting, build the reviewed allowlisted Docker context and privately provision the three exact checkpoint hashes using `DEPLOYMENT_RELEASE.md`. Replace the Vercel backend URL and rotate the secret as appropriate. Do not upload checkpoints without hosting/redistribution approval. The 4 MiB Hobby cap can remain, or the separately documented paid 10 MiB ingress configuration can be considered later.
