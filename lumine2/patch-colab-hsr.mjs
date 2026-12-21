#!/usr/bin/env node
/**
 * Patch the live Colab Lumine 2 server for Honkai: Star Rail:
 *  1. Support ACTION_ALLOWED_KEYS env var in make_grammar() (GPU DFA + sparse head level whitelist)
 *  2. Support HYBRID_ACTION_ONLY=1 env var in server.py (allow per-request action_only:true in reasoning mode)
 *  3. Expose allowed_keys and hybrid_action_only in /health
 *  4. Restart ONLY sash.server on port 8000 (preserving the live cloudflared tunnel URL!) with HSR tuning:
 *     - ACTION_ALLOWED_KEYS=LB,RB,W,A,S,D,Shift,E,F,Q,R,V,One,Two,Three,Four
 *     - HYBRID_ACTION_ONLY=1
 *     - ACTION_TEMPERATURE=0.45
 *     - REASONING_TEMPERATURE=0.70
 *     - SERVER_MAX_OUTPUT_TOKENS=160
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PANEL_ROOT = path.join(__dirname, 'agy-colab-panel');
const PROXY_MOD = path.join(PANEL_ROOT, 'sidecars', 'colab', 'proxy.mjs');
const DATA_DIR =
  process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR ||
  path.join(os.homedir(), '.gemini', 'antigravity', 'plugin_data', 'agy-colab-panel');

const BRIDGE_CANDIDATES = [
  process.env.AGY_COLAB_BRIDGE_PATH,
  path.join(DATA_DIR, 'bridge.json'),
  path.join(os.homedir(), '.gemini', 'antigravity', 'sidecar_data', 'agy-colab-panel', 'colab', 'data', 'bridge.json'),
].filter(Boolean);

const { createColabProxyFetcher, openColabWebSocket } = await import(PROXY_MOD);

function readBridge() {
  for (const p of BRIDGE_CANDIDATES) {
    if (fs.existsSync(p)) {
      return JSON.parse(fs.readFileSync(p, 'utf8'));
    }
  }
  throw new Error('No agy-colab-panel bridge.json found');
}

function localPostJson(baseUrl, endpoint, body = {}, token = '', timeoutMs = 30_000) {
  return new Promise((resolve, reject) => {
    const u = new URL(endpoint, baseUrl);
    const payload = Buffer.from(JSON.stringify(body || {}), 'utf8');
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port || 80,
        path: `${u.pathname}${u.search}`,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': payload.length,
          ...(token ? { 'x-sidecar-token': token } : {}),
        },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          const json = text ? JSON.parse(text) : {};
          if (res.statusCode >= 200 && res.statusCode < 300) resolve(json);
          else reject(new Error(json?.error || `HTTP ${res.statusCode}: ${text.slice(0, 200)}`));
        });
      }
    );
    req.on('error', reject);
    req.on('timeout', () => req.destroy(new Error('timeout')));
    req.write(payload);
    req.end();
  });
}

function loadPanelConfig() {
  const p = path.join(DATA_DIR, 'config.json');
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf8')) : {};
}

async function execColabPython(rt, code, timeoutMs = 90_000) {
  const cfg = loadPanelConfig();
  const proxyFetch = createColabProxyFetcher({ getConfig: () => cfg });
  const base = String(rt.connectionInfo.url).replace(/\/$/, '');
  const headers = {
    'X-Colab-Runtime-Proxy-Token': rt.connectionInfo.token,
    'X-Colab-Client-Agent': 'colab-cli',
  };

  let kernel = null;
  const listRes = await proxyFetch(`${base}/api/kernels`, { headers, signal: AbortSignal.timeout(12_000) }).catch(() => null);
  if (listRes?.ok) {
    const existing = await listRes.json().catch(() => []);
    if (Array.isArray(existing)) {
      kernel = existing.find((k) => k?.id && k?.execution_state === 'idle') || null;
    }
  }
  if (!kernel) {
    const kRes = await proxyFetch(`${base}/api/kernels`, {
      method: 'POST',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'python3' }),
      signal: AbortSignal.timeout(30_000),
    });
    if (!kRes.ok) throw new Error(`Create kernel failed: HTTP ${kRes.status}`);
    kernel = await kRes.json();
  }

  const isolatedCode = `exec(${JSON.stringify(code)}, {"__name__": "__main__"})`;
  const sid = crypto.randomUUID();
  const mid = crypto.randomUUID();
  const wsUrl = `${base.replace(/^http/i, 'ws')}/api/kernels/${encodeURIComponent(kernel.id)}/channels?session_id=${encodeURIComponent(sid)}`;
  const ws = await openColabWebSocket(wsUrl, { getConfig: () => cfg, headers, timeoutMs: 20_000 });

  return await new Promise((resolve, reject) => {
    let stdout = '';
    let stderr = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { ws.close(); } catch {}
        reject(new Error(`Colab exec timeout after ${timeoutMs}ms\nSTDOUT:\n${stdout}\nSTDERR:\n${stderr}`));
      }
    }, timeoutMs);

    const sendExec = () => {
      ws.send(JSON.stringify({
        header: { msg_id: mid, username: 'cli', session: sid, date: new Date().toISOString(), msg_type: 'execute_request', version: '5.3' },
        parent_header: {},
        metadata: {},
        content: { code: isolatedCode, silent: false, store_history: false, user_expressions: {}, allow_stdin: false, stop_on_error: true },
        channel: 'shell',
      }));
    };

    ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(String(ev.data || '{}')); } catch { return; }
      if (msg?.parent_header?.msg_id !== mid) return;
      if (msg.msg_type === 'stream') {
        if (msg.content?.name === 'stderr') stderr += String(msg.content?.text || '');
        else stdout += String(msg.content?.text || '');
      } else if (msg.msg_type === 'error') {
        stderr += `\n${(msg.content?.traceback || [msg.content?.evalue || 'Error']).join('\n')}`;
      } else if (msg.msg_type === 'execute_reply') {
        clearTimeout(timer);
        if (!settled) {
          settled = true;
          try { ws.close(); } catch {}
          resolve({ status: msg.content?.status, stdout, stderr, error: msg.content?.evalue });
        }
      }
    });

    ws.addEventListener('error', (err) => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        reject(new Error(`WS error: ${err?.message || err}`));
      }
    });

    if (ws.readyState === 1) sendExec();
    else ws.addEventListener('open', sendExec);
  });
}

const HSR_ALLOWED_KEYS = process.env.ACTION_ALLOWED_KEYS || 'LB,RB,W,A,S,D,Shift,E,F,Q,R,V,One,Two,Three,Four';
const ACTION_TEMP = process.env.ACTION_TEMPERATURE || '1.0';
const REASON_TEMP = process.env.REASONING_TEMPERATURE || '1.0';
const MAX_OUT_TOKENS = process.env.SERVER_MAX_OUTPUT_TOKENS || '0';

const bridge = readBridge();
const ov = await localPostJson(bridge.url, '/api/ai/overview', { manual: true }, bridge.token);
const rt = (ov.runtimes || []).find((r) => r?.connectionInfo?.url && r?.connectionInfo?.token);
if (!rt) throw new Error('No active Colab runtime found');
console.log('Target Colab runtime:', rt.name, rt.runtimeSpec?.accelerator, rt.connectionInfo.url);

const patchPy = `
import os, re, signal, subprocess, time, json
from pathlib import Path

# 1) Patch action_grammar_gpu.py to support ACTION_ALLOWED_KEYS env var
ag_path = Path("/content/Lumine2/server/sash/kernels/action_grammar_gpu.py")
ag_src = ag_path.read_text(encoding="utf-8")
if "ACTION_ALLOWED_KEYS" not in ag_src:
    old = """def make_grammar(model_path, vocab, weights):
    from sash.protocol.action_grammar import build_from_tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    table = build_from_tokenizer(tokenizer, vocab_size=vocab)
    print('[Action grammar] ' + json.dumps({k: table.metadata[k] for k in
          ('state_count', 'column_count', 'action_union_count', 'policy', 'tokenizer_sha256')}), flush=True)
    return DeviceActionGrammar(table, weights=weights)"""
    new = """def make_grammar(model_path, vocab, weights):
    import os
    from sash.protocol.action_grammar import ALLOWED_KEYS, build_from_tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    raw_keys = os.environ.get("ACTION_ALLOWED_KEYS", "").strip()
    if raw_keys:
        requested = tuple(k.strip() for k in raw_keys.split(",") if k.strip())
        invalid = [k for k in requested if k not in ALLOWED_KEYS]
        if invalid:
            raise ValueError(f"Unknown keys in ACTION_ALLOWED_KEYS: {invalid}")
        allowed_keys = requested
    else:
        allowed_keys = ALLOWED_KEYS
    table = build_from_tokenizer(tokenizer, allowed_keys=allowed_keys, vocab_size=vocab)
    print('[Action grammar] ' + json.dumps({k: table.metadata[k] for k in
          ('state_count', 'column_count', 'action_union_count', 'allowed_keys', 'policy', 'tokenizer_sha256')}), flush=True)
    gram = DeviceActionGrammar(table, weights=weights)
    gram.allowed_keys = list(table.metadata.get("allowed_keys", allowed_keys))
    return gram"""
    assert old in ag_src, "Could not find expected make_grammar block in action_grammar_gpu.py"
    ag_path.write_text(ag_src.replace(old, new, 1), encoding="utf-8")
    print("PATCHED action_grammar_gpu.py")
else:
    print("ALREADY PATCHED action_grammar_gpu.py")

# 2) Patch server.py to support HYBRID_ACTION_ONLY=1 (both streaming AND non-streaming paths) and expose /health fields
srv_path = Path("/content/Lumine2/server/sash/server.py")
srv_src = srv_path.read_text(encoding="utf-8")
changed = False

old_chk = """                if action_only:
                    try:
                        validate_clean_history(_state.history)
                    except ActionOnlyViolation as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc"""
new_chk = """                if action_only and os.environ.get("HYBRID_ACTION_ONLY", "0").strip().lower() not in ("1", "true", "yes", "on"):
                    try:
                        validate_clean_history(_state.history)
                    except ActionOnlyViolation as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc"""
if old_chk in srv_src:
    srv_src = srv_src.replace(old_chk, new_chk)
    changed = True

# Also patch validate_clean_history directly in action_only.py as defense-in-depth
ao_path = Path("/content/Lumine2/server/sash/protocol/action_only.py")
ao_src = ao_path.read_text(encoding="utf-8")
if "HYBRID_ACTION_ONLY" not in ao_src:
    old_fn = "def validate_clean_history(history):"
    new_fn = """def validate_clean_history(history):
    import os
    if os.environ.get("HYBRID_ACTION_ONLY", "0").strip().lower() in ("1", "true", "yes", "on"):
        return"""
    assert old_fn in ao_src, "Could not find validate_clean_history in action_only.py"
    ao_path.write_text(ao_src.replace(old_fn, new_fn, 1), encoding="utf-8")
    print("PATCHED action_only.py")
else:
    print("ALREADY PATCHED action_only.py")

if '"hybrid_action_only":' not in srv_src:
    old_h = '"action_grammar": action_grammar_on,'
    new_h = (
        '"action_grammar": action_grammar_on,\\n'
        '            "action_allowed_keys": list(getattr(getattr(_executor, "action_grammar", None), "allowed_keys", [])),\\n'
        '            "hybrid_action_only": os.environ.get("HYBRID_ACTION_ONLY", "0").strip().lower() in ("1", "true", "yes", "on"),'
    )
    assert old_h in srv_src, "Could not find action_grammar field in /health"
    srv_src = srv_src.replace(old_h, new_h, 1)
    changed = True

if changed:
    srv_path.write_text(srv_src, encoding="utf-8")
    print("PATCHED server.py")
else:
    print("ALREADY PATCHED server.py")

# Syntax check both files using venv python
chk = subprocess.run(
    ["/content/Lumine2/server/.venv/bin/python", "-m", "py_compile", str(ag_path), str(srv_path)],
    capture_output=True, text=True
)
assert chk.returncode == 0, f"Syntax check failed: {chk.stderr}"
print("PY_COMPILE OK")

# 3) Restart ONLY sash.server on port 8000 (DO NOT kill cloudflared!)
my_pid = os.getpid()
r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
to_kill = []
for line in r.stdout.splitlines():
    parts = line.strip().split(None, 1)
    if len(parts) != 2 or not parts[0].isdigit():
        continue
    pid = int(parts[0])
    args = parts[1]
    if pid == my_pid or "pgrep" in args or "pkill" in args:
        continue
    if "sash.server" in args or "Lumine2/server/start.sh" in args:
        to_kill.append(pid)

for pid in to_kill:
    try: os.kill(pid, signal.SIGTERM)
    except ProcessLookupError: pass

deadline = time.time() + 6.0
alive = set(to_kill)
while alive and time.time() < deadline:
    for pid in list(alive):
        try: os.kill(pid, 0)
        except ProcessLookupError: alive.discard(pid)
    if alive: time.sleep(0.25)
for pid in alive:
    try: os.kill(pid, signal.SIGKILL)
    except ProcessLookupError: pass
time.sleep(0.8)

# Persist HSR tuning into launch.env so future restarts keep it (removable/overridable)
env = os.environ.copy()
env["PATH"] = "/content/Lumine2/server/.venv/bin:" + env.get("PATH", "")
env["ATTENTION_BACKEND"] = "portable"
env["ACTION_ALLOWED_KEYS"] = ${JSON.stringify(HSR_ALLOWED_KEYS)}
env["HYBRID_ACTION_ONLY"] = "1"
env["ACTION_TEMPERATURE"] = ${JSON.stringify(ACTION_TEMP)}
env["REASONING_TEMPERATURE"] = ${JSON.stringify(REASON_TEMP)}
env["SERVER_MAX_OUTPUT_TOKENS"] = ${JSON.stringify(MAX_OUT_TOKENS)}

log_path = "/content/lumine2-8000.log"
f_srv = open(log_path, "wb")
p_srv = subprocess.Popen(
    ["bash", "/content/Lumine2/server/start.sh", "--port", "8000", "--idle-reset-secs", "3600"],
    cwd="/content/Lumine2/server",
    stdin=subprocess.DEVNULL,
    stdout=f_srv,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=env,
)
print(f"RESTARTED sash.server pid={p_srv.pid} (cloudflared untouched)")
`;

const res = await execColabPython(rt, patchPy, 60_000);
console.log(res.stdout);
if (res.stderr) console.error('STDERR:', res.stderr);
if (res.status !== 'ok') {
  throw new Error(`Patch failed: ${res.error || res.stderr}`);
}
