// Exercise the actual TypeScript handlers with an explicit upstream test double.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');

function load(relative, environment, fetch, backend) {
  const source = fs.readFileSync(path.join(__dirname, '..', relative), 'utf8');
  const code = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText;
  const exports = {};
  vm.runInNewContext(code, {
    exports, process: { env: environment }, fetch, Response, Request, Headers,
    URL, AbortSignal, Uint8Array, Error, Number,
    require: name => {
      if (name === 'server-only') return {};
      if (name === '@/lib/backend-proxy') return backend;
      if (name === './upload-limit' || name === '@/lib/upload-limit') return load('lib/upload-limit.ts', environment, fetch);
      throw new Error(name);
    },
  });
  return exports;
}

function handlers(fetch, extra = {}) {
  const environment = { NODE_ENV: 'production', BACKEND_API_URL: 'https://backend.example', BACKEND_API_TOKEN: 'test-only-secret', ...extra };
  const backend = load('lib/backend-proxy.ts', environment, fetch);
  return { backend, analyze: load('app/api/inference/analyze/route.ts', environment, fetch, backend), health: load('app/api/inference/health/route.ts', environment, fetch, backend) };
}

test('10 MiB image-sized body reaches upstream; credentials stay in the server request', async () => {
  let captured;
  const { analyze } = handlers(async (url, init) => {
    captured = { url, init };
    return Response.json({ request_id: 'test-only' });
  });
  const response = await analyze.POST(new Request('https://frontend.example/api/inference/analyze', {
    method: 'POST', headers: { 'Content-Type': 'multipart/form-data; boundary=test' }, body: new Uint8Array(10 * 1024 * 1024),
  }));
  assert.equal(response.status, 200);
  assert.equal(captured.init.body.byteLength, 10 * 1024 * 1024);
  assert.equal(captured.init.headers.get('authorization'), 'Bearer test-only-secret');
  assert.equal(captured.init.redirect, 'error');
  assert.equal(response.headers.get('authorization'), null);
  assert.equal(response.headers.get('cache-control'), 'no-store');
});

test('oversized stream without Content-Length is rejected before upstream call', async () => {
  let calls = 0;
  const { analyze, backend } = handlers(async () => { calls++; return Response.json({}); });
  const stream = new ReadableStream({ start(controller) {
    controller.enqueue(new Uint8Array(backend.MAX_PROXY_BODY_BYTES));
    controller.enqueue(new Uint8Array(1)); controller.close();
  } });
  const response = await analyze.POST(new Request('https://frontend.example/api/inference/analyze', {
    method: 'POST', headers: { 'Content-Type': 'multipart/form-data; boundary=test' }, body: stream, duplex: 'half',
  }));
  assert.equal(response.status, 413);
  assert.equal(calls, 0);
});

test('production proxy requires token and a secure backend URL', async () => {
  let calls = 0;
  for (const extra of [{ BACKEND_API_TOKEN: '' }, { BACKEND_API_URL: 'http://untrusted.example' }]) {
    const { backend } = handlers(async () => { calls++; }, extra);
    await assert.rejects(backend.callBackend('/health'));
  }
  assert.equal(calls, 0);
});

test('backend downtime produces a clean 503 without credentials', async () => {
  const { backend } = handlers(async () => { throw new Error('upstream down'); });
  let response;
  try { await backend.callBackend('/health'); } catch (error) { response = backend.unavailableResponse(error); }
  assert.equal(response.status, 503);
  assert.equal((await response.json()).detail, 'The inference service is unavailable.');
});

test('Hobby pilot caps health and multipart ingress at 4 MiB plus overhead', async () => {
  let calls = 0;
  const { health, analyze, backend } = handlers(async () => {
    calls++; return Response.json({ max_upload_bytes: 10485760, detector: { ready: true } });
  }, { NEXT_PUBLIC_MAX_UPLOAD_BYTES: '4194304' });
  assert.equal((await (await health.GET()).json()).max_upload_bytes, 4194304);
  assert.equal(backend.MAX_PROXY_BODY_BYTES, 4194304 + 65536);
  const response = await analyze.POST(new Request('https://frontend.example/api/inference/analyze', {
    method: 'POST', headers: { 'Content-Type': 'multipart/form-data; boundary=test' }, body: new Uint8Array(4500000),
  }));
  assert.equal(response.status, 413);
  assert.equal(calls, 1);
  assert.match((await response.json()).detail, /4 MiB/);
});
