#!/usr/bin/env node
/**
 * Colab G4/H100 Lumine 2 一键快速恢复与启动脚本（Mac 端执行）
 *
 * 当 Colab G4 卡被收回后，直接运行：
 *   ./colab-lumine2-up.mjs
 *
 * 自动完成：
 *   1. 确保 agy-colab-panel 后台服务运行
 *   2. 检测现有目标 GPU 实例；若被收回则自动排队抢卡（默认 G4）并开启 4 分钟保活
 *   3. 自动检测实例内是否已安装 Lumine 2；未安装则上传 colab-lumine2-setup.sh 并加速安装（SM120 + ninja 并行 + psutil 修复）
 *   4. 后台拉起 1~N 个独立 Lumine 2 服务端（--instances）及对应 cloudflared 公网隧道
 *   5. 等待所有实例模型预热完成并验收公网 /health HTTP 200，输出所有专属 MODEL_BASE_URL 与 Windows 更新命令
 */

import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PANEL_ROOT = path.join(__dirname, 'agy-colab-panel');
const PANEL_CLI = path.join(PANEL_ROOT, 'bin', 'colab-panel.mjs');
const PROXY_MOD = path.join(PANEL_ROOT, 'sidecars', 'colab', 'proxy.mjs');
const SETUP_SH_PATH = path.join(__dirname, 'colab-lumine2-setup.sh');
const STATE_PATH = path.join(__dirname, '.lumine2-colab-state.json');
const URL_PATH = path.join(__dirname, '.lumine2-colab-url');
const URLS_PATH = path.join(__dirname, '.lumine2-colab-urls.txt');

const DATA_DIR =
  process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR ||
  path.join(os.homedir(), '.gemini', 'antigravity', 'plugin_data', 'agy-colab-panel');

const BRIDGE_CANDIDATES = [
  process.env.AGY_COLAB_BRIDGE_PATH,
  path.join(DATA_DIR, 'bridge.json'),
  path.join(os.homedir(), '.gemini', 'antigravity', 'sidecar_data', 'agy-colab-panel', 'colab', 'data', 'bridge.json'),
].filter(Boolean);

let createColabProxyFetcher, openColabWebSocket;

function parseArgs(argv) {
  const opts = {
    gpu: 'G4',
    highMem: false,
    snipeInterval: 60 + Math.floor(Math.random() * 31), // 默认 60-90 秒随机间隔
    model: 'LumineResearch/Lumine2',
    port: 8000,
    instances: 1,
    instancesExplicit: false,
    idleResetSecs: 3600,
    keepalive: true,
    forceInstall: false,
    restartServer: false,
    restartTunnel: false,
    statusOnly: false,
    stopRuntime: false,
    noSnipe: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) {
        throw new Error(`参数 ${arg} 缺少取值`);
      }
      i += 1;
      return argv[i];
    };
    switch (arg) {
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '--gpu':
        opts.gpu = String(next()).toUpperCase();
        break;
      case '--high-mem':
        opts.highMem = true;
        break;
      case '--snipe-interval':
        opts.snipeInterval = Math.max(15, Math.min(300, Number(next()) || 75));
        break;
      case '--model':
        opts.model = String(next());
        break;
      case '--port':
        opts.port = Number(next()) || 8000;
        break;
      case '-n':
      case '--instances': {
        const raw = next();
        const parsed = Number(raw);
        if (!Number.isInteger(parsed) || parsed < 1 || parsed > 8) {
          throw new Error(`--instances 必须是 1 到 8 之间的整数（收到: ${raw}；G4 96GB 建议 1~4）`);
        }
        opts.instances = parsed;
        opts.instancesExplicit = true;
        break;
      }
      case '--idle-reset-secs':
        opts.idleResetSecs = Number(next()) || 3600;
        break;
      case '--no-keepalive':
        opts.keepalive = false;
        break;
      case '--no-snipe':
        opts.noSnipe = true;
        break;
      case '--force-install':
        opts.forceInstall = true;
        break;
      case '--restart':
      case '--restart-server':
        opts.restartServer = true;
        break;
      case '--restart-tunnel':
        opts.restartTunnel = true;
        break;
      case '--status':
        opts.statusOnly = true;
        break;
      case '--stop':
        opts.stopRuntime = true;
        break;
      default:
        throw new Error(`未知参数: ${arg}（使用 --help 查看用法）`);
    }
  }
  return opts;
}

function getTargetPorts(opts) {
  return Array.from({ length: opts.instances }, (_, idx) => opts.port + idx);
}

function printHelp() {
  console.log(`Colab Lumine 2 一键启动与恢复脚本

用法:
  ./colab-lumine2-up.mjs [选项]

常用模式:
  (默认)                  全自动：检测/抢 G4 卡 -> 保活 -> 安装(如未装) -> 启动服务与隧道 -> 验收 /health
  --instances <N>         同卡启动 N 个独立实例与专属隧道（如 --instances 2 监听 8000/8001；G4 建议 1~4）
  --status                仅查看当前 Colab 实例、CU 余额、所有端口的隧道与 /health 状态
  --restart-tunnel        仅重启目标端口的 cloudflared 隧道（保留已预热的 Lumine 2 服务）
  --restart-server        强制重启所有 Lumine 2 服务端与 cloudflared 隧道
  --force-install         强制重新执行 colab-lumine2-setup.sh
  --stop                  释放当前匹配的 Colab GPU 实例（停止计费）

可调参数:
  --gpu <G4|H100|A100>    目标 GPU 型号（默认: G4）
  --high-mem              抢卡时申请高内存实例
  --snipe-interval <秒>   抢卡轮询间隔（默认: 60-90 秒随机，可指定 15-300）
  --no-snipe              无活跃实例时不自动排队抢卡，直接退出
  --no-keepalive          不开启 4 分钟后台保活
  --model <repo>          HuggingFace 模型仓库（默认: LumineResearch/Lumine2）
  --port <端口>           起始监听端口（默认: 8000，多实例依次递增 +1）
  -n, --instances <数量>  独立服务端实例数（默认: 1，范围: 1~8，每实例约占 18 GiB 显存）
  --idle-reset-secs <秒>  空闲重置上下文秒数（默认: 3600）
  -h, --help              显示此帮助
`);
}

function ts() {
  return new Date().toLocaleTimeString('zh-CN', { hour12: false });
}

function log(msg) {
  console.log(`[${ts()}] ${msg}`);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function isPidAlive(pid) {
  const num = Number(pid);
  if (!Number.isInteger(num) || num <= 0) return false;
  try {
    process.kill(num, 0);
    return true;
  } catch (err) {
    return err?.code === 'EPERM';
  }
}

function loadPanelConfig() {
  const p = path.join(DATA_DIR, 'config.json');
  try {
    if (fs.existsSync(p)) return JSON.parse(fs.readFileSync(p, 'utf8'));
  } catch {}
  return {};
}

function readBridge() {
  for (const filePath of BRIDGE_CANDIDATES) {
    try {
      if (!fs.existsSync(filePath)) continue;
      const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
      if (parsed?.url && (!parsed.pid || isPidAlive(parsed.pid))) {
        return { ...parsed, filePath };
      }
    } catch {}
  }
  return null;
}

// 直接通过 node:http 访问本机 127.0.0.1，完全绕过系统 HTTP_PROXY / HTTPS_PROXY 环境变量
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
          let json = {};
          try {
            json = text ? JSON.parse(text) : {};
          } catch {
            json = { raw: text };
          }
          if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
            resolve(json);
          } else {
            reject(new Error(json?.error || `HTTP ${res.statusCode}: ${text.slice(0, 200)}`));
          }
        });
      }
    );
    req.on('timeout', () => {
      req.destroy(new Error(`请求本机面板超时 (${endpoint})`));
    });
    req.on('error', reject);
    req.write(payload);
    req.end();
  });
}

async function ensurePanelBridge() {
  let bridge = readBridge();
  if (bridge) {
    try {
      await localPostJson(bridge.url, '/api/status', {}, bridge.token, 3000);
      return bridge;
    } catch {}
  }

  log('正在启动 agy-colab-panel 后台服务...');
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [PANEL_CLI, 'start'], {
      stdio: 'inherit',
      env: { ...process.env, NODE_USE_ENV_PROXY: '0' },
    });
    child.on('exit', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`colab-panel start 失败，退出码 ${code}`));
    });
    child.on('error', reject);
  });

  bridge = readBridge();
  if (!bridge) {
    throw new Error('未找到 agy-colab-panel bridge.json，请先运行 `node agy-colab-panel/bin/colab-panel.mjs start` 检查日志');
  }
  return bridge;
}

function panelApi(bridge, endpoint, body = {}, timeoutMs = 30_000) {
  return localPostJson(bridge.url, endpoint, body, bridge.token, timeoutMs);
}

function extractRegion(url) {
  const m = String(url || '').match(/\.([a-z0-9-]+)\.prod\.r\.colab\.dev/i);
  return m ? m[1] : '';
}

function matchRuntime(runtimes, targetGpu) {
  if (!Array.isArray(runtimes) || runtimes.length === 0) return null;
  const upper = String(targetGpu || '').toUpperCase();
  const exact = runtimes.find((rt) => {
    const spec = rt?.runtimeSpec || {};
    const acc = String(spec.accelerator || rt?.accelerator || '').toUpperCase();
    const gpuName = String(rt?.resources?.gpus?.[0]?.name || rt?.gpuName || '').toUpperCase();
    if (!upper) return true;
    return acc === upper || acc.includes(upper) || (upper === 'G4' && gpuName.includes('RTX PRO 6000'));
  });
  return exact || null;
}

function formatRuntimeSummary(rt) {
  const spec = rt?.runtimeSpec || {};
  const gpu = spec.accelerator || rt?.accelerator || 'UNKNOWN';
  const shape = String(spec.shape || rt?.shape || 'STANDARD').replace(/^SHAPE_/, '');
  const region = extractRegion(rt?.connectionInfo?.url) || rt?.region || '-';
  const g0 = rt?.resources?.gpus?.[0];
  const gpuName = g0?.name || rt?.gpuName || '';
  const vramStr =
    Number.isFinite(Number(g0?.memoryUsedBytes)) && Number.isFinite(Number(g0?.memoryTotalBytes))
      ? ` | VRAM ${(Number(g0.memoryUsedBytes) / 1024 ** 3).toFixed(1)}G/${(Number(g0.memoryTotalBytes) / 1024 ** 3).toFixed(1)}G`
      : '';
  return `${rt?.name || '?'} [${gpu}] (${shape} | ${region}${gpuName ? ` | ${gpuName}` : ''}${vramStr})`;
}

async function ensureRuntime(bridge, opts) {
  let ov = await panelApi(bridge, '/api/ai/overview', { manual: true });
  let rt = matchRuntime(ov.runtimes, opts.gpu);

  if (rt?.connectionInfo?.url && rt?.connectionInfo?.token) {
    log(`复用已有 Colab 实例: ${formatRuntimeSummary(rt)}`);
    return { rt, overview: ov };
  }

  if (opts.noSnipe) {
    throw new Error(`当前没有活跃的 ${opts.gpu} 实例（已指定 --no-snipe，未自动抢卡）`);
  }

  log(`未检测到活跃的 ${opts.gpu} 实例，正在启动自动抢卡队列（每 ${opts.snipeInterval} 秒一次）...`);
  const startRes = await panelApi(bridge, '/api/ai/queue/start', {
    accelerator: opts.gpu,
    variant: 'GPU',
    shape: opts.highMem ? 'HIGH_MEM' : 'STANDARD',
    interval: opts.snipeInterval,
  });
  if (startRes?.ok === false) {
    throw new Error(`启动抢卡失败: ${startRes.error || JSON.stringify(startRes)}`);
  }

  let lastStatus = '';
  while (true) {
    await sleep(8000);
    const qRes = await panelApi(bridge, '/api/ai/queue/status', {});
    const q = qRes?.queue || qRes || {};
    const statusLine = `抢卡中: attempts=${q.attempts ?? 0} | ${q.status_text || ''}${q.last_error ? ` | ${q.last_error}` : ''}`;
    if (statusLine !== lastStatus) {
      log(statusLine);
      lastStatus = statusLine;
    }

    ov = await panelApi(bridge, '/api/ai/overview', { manual: true });
    rt = matchRuntime(ov.runtimes, opts.gpu);
    if (rt?.connectionInfo?.url && rt?.connectionInfo?.token) {
      log(`🎉 成功抢到实例: ${formatRuntimeSummary(rt)}`);
      return { rt, overview: ov };
    }

    if (q.running === false && !rt) {
      throw new Error(`抢卡队列已停止但未获取到 ${opts.gpu} 实例: ${q.last_error || q.status_text || '未知原因'}`);
    }
  }
}

function createColabClient(rt) {
  const cfg = loadPanelConfig();
  const proxyFetch = createColabProxyFetcher({ getConfig: () => cfg });
  const base = String(rt.connectionInfo.url).replace(/\/$/, '');
  const headers = {
    'X-Colab-Runtime-Proxy-Token': rt.connectionInfo.token,
    'X-Colab-Client-Agent': 'colab-cli',
  };

  async function readTextFile(relPath) {
    const clean = relPath.replace(/^\/+/, '');
    const res = await proxyFetch(`${base}/api/contents/${clean}`, { headers, signal: AbortSignal.timeout(15_000) });
    if (res.status === 404) return null;
    if (!res.ok) throw new Error(`读取远端文件失败 (${clean}): HTTP ${res.status}`);
    const j = await res.json();
    return String(j.content ?? '');
  }

  async function writeTextFile(relPath, content) {
    const clean = relPath.replace(/^\/+/, '');
    const res = await proxyFetch(`${base}/api/contents/${clean}`, {
      method: 'PUT',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        type: 'file',
        format: 'text',
        content,
      }),
      signal: AbortSignal.timeout(20_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new Error(`上传远端文件失败 (${clean}): HTTP ${res.status} ${text.slice(0, 200)}`);
    }
  }

  async function execPython(code, timeoutMs = 60_000) {
    let kernel = null;
    let createdKernel = false;

    const listRes = await proxyFetch(`${base}/api/kernels`, {
      headers,
      signal: AbortSignal.timeout(12_000),
    }).catch(() => null);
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
      if (!kRes.ok) {
        throw new Error(`创建 Colab Python Kernel 失败: HTTP ${kRes.status}`);
      }
      kernel = await kRes.json();
      createdKernel = true;
    }

    const isolatedCode = `exec(${JSON.stringify(code)}, {"__name__": "__main__"})`;
    const sid = crypto.randomUUID();
    const mid = crypto.randomUUID();
    const wsUrl = `${base.replace(/^http/i, 'ws')}/api/kernels/${encodeURIComponent(kernel.id)}/channels?session_id=${encodeURIComponent(sid)}`;

    let ws = null;
    try {
      ws = await openColabWebSocket(wsUrl, {
        getConfig: () => cfg,
        headers,
        timeoutMs: 20_000,
      });

      return await new Promise((resolve, reject) => {
        let stdout = '';
        let stderr = '';
        let settled = false;
        let gotReply = false;
        let gotIdle = false;
        let replyStatus = 'ok';
        let errorInfo = null;

        const finish = (err) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          try {
            ws?.close();
          } catch {}
          if (err) reject(err);
          else resolve({ stdout, stderr, status: replyStatus, error: errorInfo });
        };

        const maybeFinish = () => {
          if (gotReply && gotIdle) finish(null);
        };

        const timer = setTimeout(() => finish(new Error(`Colab Kernel 执行超时 (${timeoutMs}ms)`)), timeoutMs);

        ws.addEventListener('open', () => {
          ws.send(
            JSON.stringify({
              header: {
                msg_id: mid,
                session: sid,
                username: 'colab-lumine2-up',
                date: new Date().toISOString(),
                msg_type: 'execute_request',
                version: '5.3',
              },
              parent_header: {},
              metadata: {},
              content: {
                code: isolatedCode,
                silent: false,
                store_history: false,
                user_expressions: {},
                allow_stdin: false,
                stop_on_error: true,
              },
              channel: 'shell',
            })
          );
        });

        ws.addEventListener('message', (ev) => {
          try {
            const msg = JSON.parse(String(ev.data || '{}'));
            if (msg?.parent_header?.msg_id !== mid) return;
            if (msg.msg_type === 'stream') {
              if (msg.content?.name === 'stderr') stderr += String(msg.content?.text || '');
              else stdout += String(msg.content?.text || '');
            } else if (msg.msg_type === 'error') {
              errorInfo = `${msg.content?.ename || 'Error'}: ${msg.content?.evalue || ''}`;
            } else if (msg.msg_type === 'execute_reply') {
              gotReply = true;
              replyStatus = msg.content?.status || 'ok';
              maybeFinish();
            } else if (msg.msg_type === 'status' && msg.content?.execution_state === 'idle') {
              gotIdle = true;
              maybeFinish();
            }
          } catch {}
        });

        ws.addEventListener('error', (e) => finish(new Error(`Colab WebSocket 错误: ${e?.message || 'ws_error'}`)));
        ws.addEventListener('close', () => {
          if (!settled) {
            if (gotReply) finish(null);
            else finish(new Error('Colab WebSocket 提前关闭'));
          }
        });
      });
    } finally {
      if (createdKernel && kernel?.id) {
        try {
          await proxyFetch(`${base}/api/kernels/${encodeURIComponent(kernel.id)}`, {
            method: 'DELETE',
            headers,
            signal: AbortSignal.timeout(8000),
          });
        } catch {}
      }
    }
  }

  return { readTextFile, writeTextFile, execPython };
}

async function probeRemoteState(colab, opts) {
  const modelDir = `/content/models/${path.basename(opts.model)}`;
  const targetPorts = getTargetPorts(opts);
  const py = `
import json, os, re, subprocess, urllib.request

target_ports = ${JSON.stringify(targetPorts)}
my_pid = str(os.getpid())

def list_procs():
    r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
    items = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[0] != my_pid:
            items.append((parts[0], parts[1]))
    return items

procs = list_procs()
server_by_port = {}
tunnel_by_port = {}
install_pids = []
all_server_pids = []
all_tunnel_pids = []

for pid, args in procs:
    if "pgrep" in args or "pkill" in args:
        continue
    if "colab-lumine2-setup.sh" in args:
        install_pids.append(pid)
    if "sash.server" in args or "Lumine2/server/start.sh" in args:
        all_server_pids.append(pid)
        m = re.search(r"--port(?:=|\\s+)(\\d+)", args)
        p = int(m.group(1)) if m else 8000
        server_by_port.setdefault(p, []).append(pid)
    if "cloudflared" in args and "tunnel" in args:
        all_tunnel_pids.append(pid)
        m = re.search(r"127\\.0\\.0\\.1:(\\d+)", args)
        p = int(m.group(1)) if m else 8000
        tunnel_by_port.setdefault(p, []).append(pid)

def read_tunnel_url(port):
    candidates = [f"/content/cloudflared-{port}.log"]
    if port == 8000:
        candidates.append("/content/cloudflared.log")
    for pth in candidates:
        if os.path.exists(pth):
            txt = open(pth, "r", errors="ignore").read()
            m = re.findall(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", txt)
            if m:
                return m[-1]
    return None

def resolve_server_log(port):
    p_log = f"/content/lumine2-{port}.log"
    if os.path.exists(p_log):
        return p_log
    if port == 8000 and os.path.exists("/content/lumine2.log"):
        return "/content/lumine2.log"
    return p_log

all_ports = sorted(set(target_ports) | set(server_by_port.keys()) | set(tunnel_by_port.keys()))
ports_info = {}
active_ports = []

for p in all_ports:
    health_ok = False
    health_json = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=3) as resp:
            if resp.status == 200:
                health_json = json.loads(resp.read().decode("utf-8"))
                health_ok = health_json.get("status") == "ok"
    except Exception:
        pass
    s_pids = server_by_port.get(p, [])
    t_pids = tunnel_by_port.get(p, [])
    if s_pids or t_pids or health_ok:
        active_ports.append(p)
    ports_info[str(p)] = {
        "port": p,
        "server_pids": s_pids,
        "tunnel_pids": t_pids,
        "local_health_ok": health_ok,
        "engine": health_json.get("engine") if isinstance(health_json, dict) else None,
        "arch_name": health_json.get("arch_name") if isinstance(health_json, dict) else None,
        "kv_backend": health_json.get("kv_backend") if isinstance(health_json, dict) else None,
        "tunnel_url": read_tunnel_url(p) if t_pids else None,
        "server_log": resolve_server_log(p),
    }

install_rc = None
if os.path.exists("/content/install.rc"):
    try:
        install_rc = int(open("/content/install.rc").read().strip())
    except Exception:
        install_rc = -1

primary = ports_info.get(str(target_ports[0]), {})
out = {
    "has_repo": os.path.isdir("/content/Lumine2/server"),
    "has_venv": os.path.exists("/content/Lumine2/server/.venv/bin/python"),
    "has_model": os.path.exists(${JSON.stringify(`${modelDir}/config.json`)}),
    "has_cloudflared": os.path.exists("/usr/local/bin/cloudflared"),
    "server_pids": all_server_pids,
    "cloudflared_pids": all_tunnel_pids,
    "install_pids": install_pids,
    "install_rc": install_rc,
    "ports": ports_info,
    "active_ports": active_ports,
    "local_health_ok": bool(primary.get("local_health_ok")),
    "tunnel_url": primary.get("tunnel_url"),
}
print(json.dumps(out))
`;
  const res = await colab.execPython(py, 30_000);
  if (res.status !== 'ok') {
    throw new Error(`探测 Colab 状态失败: ${res.error || res.stderr}`);
  }
  const line = res.stdout.trim().split('\n').filter(Boolean).pop();
  return JSON.parse(line);
}

async function checkPublicHealth(tunnelUrl, timeoutMs = 8000) {
  if (!tunnelUrl) return { ok: false, status: 0, error: 'no_url' };
  const target = `${tunnelUrl.replace(/\/$/, '')}/health`;
  const t0 = Date.now();
  return await new Promise((resolve) => {
    const req = https.get(target, { timeout: timeoutMs }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const ms = Date.now() - t0;
        const text = Buffer.concat(chunks).toString('utf8');
        try {
          const json = JSON.parse(text);
          resolve({ ok: res.statusCode === 200 && json?.status === 'ok', status: res.statusCode, ms, json });
        } catch {
          resolve({ ok: false, status: res.statusCode, ms, error: text.slice(0, 120) });
        }
      });
    });
    req.on('timeout', () => {
      req.destroy();
      resolve({ ok: false, status: 0, ms: Date.now() - t0, error: 'timeout' });
    });
    req.on('error', (err) => {
      resolve({ ok: false, status: 0, ms: Date.now() - t0, error: err.message });
    });
  });
}

async function runRemoteInstall(colab, opts, { attachOnly = false } = {}) {
  if (!attachOnly) {
    if (!fs.existsSync(SETUP_SH_PATH)) {
      throw new Error(`未找到本地安装脚本: ${SETUP_SH_PATH}`);
    }
    const setupContent = fs.readFileSync(SETUP_SH_PATH, 'utf8');
    log('上传 colab-lumine2-setup.sh 到 Colab /content/colab-lumine2-setup.sh ...');
    await colab.writeTextFile('content/colab-lumine2-setup.sh', setupContent);

    log(`在 Colab 后台启动 Lumine 2 安装（模型: ${opts.model}，仅编译当前 GPU SM 架构 + ninja 并行）...`);
    const launchPy = `
import os, shlex, subprocess
for p in ("/content/install.rc", "/content/install.log"):
    try:
        os.remove(p)
    except FileNotFoundError:
        pass
cmd = (
    "chmod +x /content/colab-lumine2-setup.sh && "
    "bash /content/colab-lumine2-setup.sh " + shlex.quote(${JSON.stringify(opts.model)}) + " > /content/install.log 2>&1; "
    "echo $? > /content/install.rc"
)
p = subprocess.Popen(
    ["bash", "-lc", cmd],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print("INSTALL_PID", p.pid)
`;
    const launchRes = await colab.execPython(launchPy, 30_000);
    if (launchRes.status !== 'ok') {
      throw new Error(`启动远端安装失败: ${launchRes.error || launchRes.stderr}`);
    }
    log(`安装进程已启动 (${launchRes.stdout.trim()})，等待完成（全新 G4 约 6~10 分钟）...`);
  } else {
    log('检测到 Colab 正在运行安装任务，自动挂载继续等待其完成...');
  }

  let lastPrintedLine = '';
  const startedAt = Date.now();
  while (true) {
    await sleep(12_000);
    const rcText = await colab.readTextFile('content/install.rc');
    const logText = (await colab.readTextFile('content/install.log')) || '';
    const lines = logText.split('\n').map((l) => l.trim()).filter(Boolean);
    const latest = lines[lines.length - 1] || '';
    const elapsedMin = ((Date.now() - startedAt) / 60_000).toFixed(1);

    if (latest && latest !== lastPrintedLine) {
      log(`[安装 ${elapsedMin}m | ${lines.length}行] ${latest.slice(0, 140)}`);
      lastPrintedLine = latest;
    }

    if (rcText !== null && rcText.trim() !== '') {
      const rc = Number(rcText.trim());
      if (rc === 0) {
        log(`✅ Lumine 2 服务端安装与冒烟校验全部完成！（耗时 ${elapsedMin} 分钟）`);
        return;
      }
      console.error('\n--- /content/install.log 最后 40 行 ---');
      console.error(lines.slice(-40).join('\n'));
      throw new Error(`Colab 安装失败，退出码: ${rc}`);
    }
  }
}

async function startRemoteServices(
  colab,
  opts,
  { serverPorts = [], tunnelPorts = [], stopPorts = [], killAll = false } = {}
) {
  const py = `
import json, os, re, signal, subprocess, time

server_ports = ${JSON.stringify(serverPorts)}
tunnel_ports = ${JSON.stringify(tunnelPorts)}
stop_ports = ${JSON.stringify(stopPorts)}
kill_all = ${killAll ? 'True' : 'False'}
my_pid = str(os.getpid())

def list_procs():
    r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
    items = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[0] != my_pid:
            items.append((int(parts[0]), parts[1]))
    return items

def kill_pids(pids):
    if not pids:
        return
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 4.0
    alive = set(pids)
    while alive and time.time() < deadline:
        for pid in list(alive):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive.discard(pid)
        if alive:
            time.sleep(0.25)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

kill_server_ports = set(stop_ports) | set(server_ports)
kill_tunnel_ports = set(stop_ports) | set(tunnel_ports)
to_kill = []

for pid, args in list_procs():
    if "pgrep" in args or "pkill" in args:
        continue
    if "sash.server" in args or "Lumine2/server/start.sh" in args:
        m = re.search(r"--port(?:=|\\s+)(\\d+)", args)
        p = int(m.group(1)) if m else 8000
        if kill_all or p in kill_server_ports:
            to_kill.append(pid)
    elif "cloudflared" in args and "tunnel" in args:
        m = re.search(r"127\\.0\\.0\\.1:(\\d+)", args)
        p = int(m.group(1)) if m else 8000
        if kill_all or p in kill_tunnel_ports:
            to_kill.append(pid)

if to_kill:
    kill_pids(sorted(set(to_kill)))
    time.sleep(0.5)

env = os.environ.copy()
env["PATH"] = "/content/Lumine2/server/.venv/bin:" + env.get("PATH", "")

# 若当前环境未安装 flash_attn（例如 Colab L4 SM89 免编译路径），自动启用 portable 后端
if "ATTENTION_BACKEND" not in env:
    chk = subprocess.run(
        ["/content/Lumine2/server/.venv/bin/python", "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('flash_attn') else 1)"],
        stderr=subprocess.DEVNULL,
    )
    if chk.returncode != 0:
        env["ATTENTION_BACKEND"] = "portable"
        print("AUTO_BACKEND portable (flash_attn not installed)")

started_servers = {}
started_tunnels = {}

for idx, p in enumerate(server_ports):
    if idx > 0:
        time.sleep(3)
    log_path = f"/content/lumine2-{p}.log"
    f_srv = open(log_path, "wb")
    p_srv = subprocess.Popen(
        ["bash", "/content/Lumine2/server/start.sh", "--port", str(p), "--idle-reset-secs", "${opts.idleResetSecs}"],
        cwd="/content/Lumine2/server",
        stdin=subprocess.DEVNULL,
        stdout=f_srv,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    started_servers[str(p)] = p_srv.pid
    print(f"SERVER_STARTED port={p} pid={p_srv.pid} log={log_path}")

def spawn_tunnel(port):
    cf_log = f"/content/cloudflared-{port}.log"
    for stale in ([cf_log, "/content/cloudflared.log"] if port == 8000 else [cf_log]):
        try:
            os.remove(stale)
        except FileNotFoundError:
            pass
    f_cf = open(cf_log, "wb")
    p_cf = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdin=subprocess.DEVNULL,
        stdout=f_cf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    started_tunnels[str(port)] = p_cf.pid
    print(f"TUNNEL_STARTED port={port} pid={p_cf.pid} log={cf_log}")
    return p_cf

tunnel_procs = {}
tunnel_retries = {}
for p in tunnel_ports:
    tunnel_procs[p] = spawn_tunnel(p)
    tunnel_retries[p] = 0

tunnel_urls = {}
if tunnel_ports:
    for _ in range(45):
        all_found = True
        for p in tunnel_ports:
            key = str(p)
            if key in tunnel_urls:
                continue
            cf_log = f"/content/cloudflared-{p}.log"
            if os.path.exists(cf_log):
                txt = open(cf_log, "r", errors="ignore").read()
                m = re.findall(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", txt)
                if m:
                    tunnel_urls[key] = m[-1]
                    continue
                if ("status 429" in txt or tunnel_procs[p].poll() is not None) and tunnel_retries[p] < 3:
                    tunnel_retries[p] += 1
                    print(f"TUNNEL_RETRY port={p} attempt={tunnel_retries[p]} (429/exited)")
                    time.sleep(2)
                    tunnel_procs[p] = spawn_tunnel(p)
            all_found = False
        if all_found:
            break
        time.sleep(1)

print("RESULT_JSON " + json.dumps({
    "server_pids": started_servers,
    "tunnel_pids": started_tunnels,
    "tunnel_urls": tunnel_urls,
}))
`;
  const timeoutMs = Math.max(60_000, 45_000 + serverPorts.length * 5_000);
  const res = await colab.execPython(py, timeoutMs);
  if (res.status !== 'ok') {
    throw new Error(`拉起远端服务失败: ${res.error || res.stderr}`);
  }
  const lines = res.stdout.trim().split('\n');
  let result = { server_pids: {}, tunnel_pids: {}, tunnel_urls: {} };
  for (const line of lines) {
    if (line.startsWith('RESULT_JSON ')) {
      result = JSON.parse(line.slice('RESULT_JSON '.length).trim());
    } else if (line.trim()) {
      log(line.trim());
    }
  }
  return result;
}

async function readRemoteServerLogTail(colab, port) {
  const candidates = [`content/lumine2-${port}.log`];
  if (port === 8000) candidates.push('content/lumine2.log');
  for (const rel of candidates) {
    const text = await colab.readTextFile(rel).catch(() => null);
    if (text) return { rel, text };
  }
  return { rel: `content/lumine2-${port}.log`, text: '' };
}

async function waitForHealth(colab, instances, opts) {
  const pending = instances.filter((it) => !it.health?.ok);
  if (pending.length === 0) return instances;

  const total = instances.length;
  log(
    total > 1
      ? `等待 ${pending.length}/${total} 个实例完成 FP8 量化与 CUDA Graph 预热（通常 1~4 分钟）...`
      : `等待模型加载 FP8 量化与 CUDA Graph 预热（通常 1~3 分钟）...`
  );

  const startedAt = Date.now();
  const deadline = startedAt + 12 * 60 * 1000;
  const lastLogByPort = new Map();
  let tick = 0;

  while (Date.now() < deadline) {
    tick += 1;
    const stillPending = instances.filter((it) => !it.health?.ok);
    if (stillPending.length === 0) return instances;

    const results = await Promise.all(
      stillPending.map(async (it) => ({ it, pub: await checkPublicHealth(it.tunnelUrl, 8000) }))
    );

    for (const { it, pub } of results) {
      if (pub.ok) {
        it.health = pub;
        const readyCount = instances.filter((x) => x.health?.ok).length;
        const prefix = total > 1 ? `[实例 #${it.index} | 端口 ${it.port} | ${readyCount}/${total}] ` : '';
        log(
          `✅ ${prefix}公网 /health 验收通过！HTTP 200 | 耗时 ${pub.ms}ms | engine=${pub.json?.engine} | arch=${pub.json?.arch_name} | kv=${pub.json?.kv_backend}`
        );
      }
    }

    const remaining = instances.filter((it) => !it.health?.ok);
    if (remaining.length === 0) return instances;

    for (const it of remaining) {
      const { text } = await readRemoteServerLogTail(colab, it.port);
      const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
      const tail = lines[lines.length - 1] || '';
      if (tail && tail !== lastLogByPort.get(it.port)) {
        const tag = total > 1 ? `[端口 ${it.port} 日志]` : '[服务端日志]';
        log(`${tag} ${tail.slice(0, 140)}`);
        lastLogByPort.set(it.port, tail);
      }
    }

    // 启动 25 秒后定期检查是否有实例进程异常退出（如显存 OOM），避免傻等超时
    if (Date.now() - startedAt > 25_000 && tick % 2 === 0) {
      const probe = await probeRemoteState(colab, opts).catch(() => null);
      if (probe?.ports) {
        for (const it of remaining) {
          const info = probe.ports[String(it.port)];
          if (info && !info.local_health_ok && (!info.server_pids || info.server_pids.length === 0)) {
            const { rel, text } = await readRemoteServerLogTail(colab, it.port);
            const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
            console.error(`\n--- /${rel} 最后 30 行 ---`);
            console.error(lines.slice(-30).join('\n') || '(空日志)');
            throw new Error(
              `端口 ${it.port}（实例 #${it.index}）的服务进程已提前退出，请检查上方日志（如显存 OOM 可减少 --instances 数量）`
            );
          }
        }
      }
    }

    await sleep(10_000);
  }

  const unreadyPorts = instances.filter((it) => !it.health?.ok).map((it) => it.port);
  throw new Error(
    `等待 Lumine 2 /health 就绪超时（12 分钟），未就绪端口: [${unreadyPorts.join(', ')}]，请检查 Colab /content/lumine2-*.log`
  );
}

function saveState(state) {
  fs.writeFileSync(STATE_PATH, JSON.stringify(state, null, 2) + '\n', 'utf8');
  if (state.tunnelUrl) {
    fs.writeFileSync(URL_PATH, state.tunnelUrl + '\n', 'utf8');
  }
  if (Array.isArray(state.instances) && state.instances.length > 0) {
    const lines = state.instances.map((it) => it.tunnelUrl).filter(Boolean);
    if (lines.length > 0) {
      fs.writeFileSync(URLS_PATH, lines.join('\n') + '\n', 'utf8');
    }
  }
}

function printReadySummary({ rt, overview, instances, opts }) {
  const ccu = overview?.ccu_info || {};
  const rawBal = ccu.balance ?? ccu.remaining_cu ?? overview?.subscription?.remaining_cu;
  const balance = rawBal !== undefined && rawBal !== null ? Number(rawBal).toFixed(2) : '?';
  const rate =
    ccu.hourly_rate !== undefined && ccu.hourly_rate !== null ? Number(ccu.hourly_rate).toFixed(2) : '?';
  const primary = instances[0];
  const engine = primary?.health?.json?.engine || 'sash';
  const arch = primary?.health?.json?.arch_name || '-';
  const kv = primary?.health?.json?.kv_backend || '-';

  console.log('\n============================================================');
  console.log(
    instances.length > 1
      ? `🚀 Colab Lumine 2 服务端已就绪！（共 ${instances.length} 个独立实例）`
      : '🚀 Colab Lumine 2 服务端已就绪！'
  );
  console.log('============================================================');
  console.log(`实例:       ${formatRuntimeSummary(rt)}`);
  console.log(`引擎:       ${engine} | ${arch} | ${kv}`);
  console.log(`算力余额:   ${balance} CU (消耗 ${rate} CU/h，多实例不额外加费)`);

  if (instances.length === 1) {
    console.log(`公网地址:   ${primary.tunnelUrl}`);
    console.log(`健康检查:   ${primary.tunnelUrl}/health`);
    console.log(`已保存至:   ${URL_PATH}`);
  } else {
    console.log(`已保存至:   ${URLS_PATH}（主链接同步写入 ${URL_PATH}）`);
    console.log('');
    console.log('🔗 专属公网链接（每人分配 1 条，完全独立上下文，切勿多人共用同一条）:');
    for (const it of instances) {
      const label = it.index === 1 ? '本机推荐' : `朋友 ${it.index - 1}`;
      const latency = it.health?.ms !== undefined ? `${it.health.ms}ms` : 'ok';
      console.log(`  #${it.index} [端口 ${it.port} · ${label}]  ${it.tunnelUrl}  (HTTP 200, ${latency})`);
    }
  }

  console.log('');
  console.log('📋 Windows 临时设置服务地址并启动客户端（PowerShell，需已适配星铁）:');
  console.log(`  Set-Location "$HOME\\Lumine2\\client"`);
  console.log(`  $env:MODEL_BASE_URL = "${primary.tunnelUrl}"`);
  console.log(`  .\\.venv\\Scripts\\python.exe .\\run.py --game star_rail_cn --start-delay 5 --max-steps 0`);

  if (instances.length > 1) {
    console.log('');
    console.log('👥 朋友端 client\\.env 配置（每人填上面对应的一条）:');
    for (const it of instances.slice(1)) {
      console.log(`  朋友 ${it.index - 1}: MODEL_BASE_URL=${it.tunnelUrl}`);
    }
  }

  console.log('');
  console.log('🛑 不用时一键释放实例（停止烧 CU）:');
  console.log(`  ./colab-lumine2-up.mjs --stop --gpu ${opts.gpu}`);
  console.log('============================================================\n');
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  ({ createColabProxyFetcher, openColabWebSocket } = await import(PROXY_MOD));
  const targetPorts = getTargetPorts(opts);
  const bridge = await ensurePanelBridge();
  const auth = await panelApi(bridge, '/api/ai/status', {});
  if (!auth?.logged_in && !auth?.loggedIn && !auth?.authenticated && !auth?.email) {
    // 兼容不同字段，进一步检查 overview
    const testOv = await panelApi(bridge, '/api/ai/overview', { manual: false }).catch(() => null);
    if (!testOv || testOv.ok === false) {
      throw new Error('Colab 账号未登录，请先运行 `node agy-colab-panel/bin/colab-panel.mjs login`');
    }
  }

  if (opts.stopRuntime) {
    const ov = await panelApi(bridge, '/api/ai/overview', { manual: true });
    const rt = matchRuntime(ov.runtimes, opts.gpu);
    if (!rt) {
      log(`当前没有运行中的 ${opts.gpu} 实例，无需释放。`);
      return;
    }
    log(`正在释放 Colab 实例: ${rt.name} ...`);
    const delRes = await panelApi(bridge, '/api/ai/runtime/delete', { name: rt.name });
    if (delRes?.ok === false) {
      throw new Error(`释放失败: ${delRes.error || JSON.stringify(delRes)}`);
    }
    log(`✅ 已释放 ${rt.name}，计费已停止。`);
    return;
  }

  if (opts.statusOnly) {
    const ov = await panelApi(bridge, '/api/ai/overview', { manual: true });
    const rt = matchRuntime(ov.runtimes, opts.gpu);
    if (!rt) {
      log(`当前无活跃 ${opts.gpu} 实例（总活跃实例: ${(ov.runtimes || []).length}）。`);
      return;
    }
    log(`活跃实例: ${formatRuntimeSummary(rt)}`);
    const colab = createColabClient(rt);
    const st = await probeRemoteState(colab, opts);
    const displayPorts = Array.from(new Set([...targetPorts, ...(st.active_ports || [])])).sort((a, b) => a - b);
    log(
      `远端状态: venv=${st.has_venv} model=${st.has_model} 活跃端口=[${(st.active_ports || []).join(',')}] totalServerPids=${st.server_pids.length} totalTunnelPids=${st.cloudflared_pids.length}`
    );

    const checks = await Promise.all(
      displayPorts.map(async (p) => {
        const info = st.ports?.[String(p)] || {
          port: p,
          server_pids: [],
          tunnel_pids: [],
          local_health_ok: false,
          tunnel_url: null,
        };
        const pub = info.tunnel_url ? await checkPublicHealth(info.tunnel_url, 8000) : null;
        return { port: p, info, pub };
      })
    );

    for (const { port, info, pub } of checks) {
      const pubText = !info.tunnel_url
        ? '无隧道'
        : pub?.ok
          ? `HTTP 200 (${pub.ms}ms, ${pub.json?.engine}/${pub.json?.arch_name})`
          : `不可用 (${pub?.error || `HTTP ${pub?.status}`})`;
      log(
        `  - 端口 ${port}: localHealth=${info.local_health_ok} serverPids=[${info.server_pids.join(',')}] tunnelPids=[${info.tunnel_pids.join(',')}] -> ${info.tunnel_url || '-'} (${pubText})`
      );
    }
    return;
  }

  // 主流程：确保 G4 实例存在（被收回则自动抢卡）
  const { rt, overview } = await ensureRuntime(bridge, opts);

  if (opts.instances > 1) {
    const totalBytes = Number(rt?.resources?.gpus?.[0]?.memoryTotalBytes || 0);
    const totalGiB = totalBytes > 0 ? totalBytes / 1024 ** 3 : 0;
    const estGiB = opts.instances * 18;
    if (totalGiB > 0 && estGiB > totalGiB) {
      log(
        `⚠️ 显存提醒：当前 GPU 显存约 ${totalGiB.toFixed(1)} GiB，启动 ${opts.instances} 个实例预计需 ~${estGiB} GiB，可能触发 OOM（G4 96GB 建议 1~4 个实例）`
      );
    } else {
      log(`多实例模式：目标 ${opts.instances} 个独立实例，端口 [${targetPorts.join(', ')}]（预计显存 ~${estGiB} GiB）`);
    }
  }

  if (opts.keepalive) {
    await panelApi(bridge, '/api/ai/runtime/keepalive', { enabled: true, trigger: false }).catch((err) => {
      log(`⚠️ 开启保活提示: ${err.message}`);
    });
    log('已确保 4 分钟后台保活开启');
  }

  const colab = createColabClient(rt);
  let state = await probeRemoteState(colab, opts);
  log(
    `远端探测: repo=${state.has_repo} venv=${state.has_venv} model=${state.has_model} cloudflared=${state.has_cloudflared} 活跃端口=[${(state.active_ports || []).join(',')}]`
  );

  // 1) 如环境未完整安装（新抢的卡）或指定 --force-install，先执行安装
  const needInstall =
    opts.forceInstall || !state.has_repo || !state.has_venv || !state.has_model || !state.has_cloudflared;
  if (needInstall) {
    const attachOnly = !opts.forceInstall && Array.isArray(state.install_pids) && state.install_pids.length > 0;
    await runRemoteInstall(colab, opts, { attachOnly });
    state = await probeRemoteState(colab, opts);
  } else {
    log('检测到 Lumine 2 环境与权重已就绪，跳过安装阶段。');
  }

  // 2) 计算每个目标端口的操作计划（支持无感扩容、单端口补启、仅重启隧道、或全量重启）
  const extraActivePorts = (state.active_ports || []).filter((p) => !targetPorts.includes(p));
  const reusedByPort = new Map();
  const serverPortsToStart = [];
  const tunnelPortsToStart = [];
  let stopPorts = [];
  let killAll = false;

  if (opts.restartServer || opts.forceInstall) {
    killAll = true;
    serverPortsToStart.push(...targetPorts);
    tunnelPortsToStart.push(...targetPorts);
  } else {
    // 并行检查已有本地健康实例的公网隧道连通性
    const targetChecks = await Promise.all(
      targetPorts.map(async (p) => {
        const info = state.ports?.[String(p)] || {};
        if (info.local_health_ok && !opts.restartTunnel && info.tunnel_url) {
          const pub = await checkPublicHealth(info.tunnel_url, 8000);
          return { port: p, info, pub };
        }
        return { port: p, info, pub: null };
      })
    );

    for (const { port, info, pub } of targetChecks) {
      if (info.local_health_ok) {
        if (pub?.ok) {
          reusedByPort.set(port, { tunnelUrl: info.tunnel_url, health: pub });
        } else {
          if (opts.restartTunnel) {
            log(`[端口 ${port}] 按 --restart-tunnel 保留服务，仅重启 cloudflared 隧道`);
          } else {
            log(
              `[端口 ${port}] 本地服务健康但公网隧道不可达 (${pub?.error || pub?.status || 'no_url'})，仅重启隧道`
            );
          }
          tunnelPortsToStart.push(port);
        }
      } else {
        serverPortsToStart.push(port);
        tunnelPortsToStart.push(port);
      }
    }

    if (extraActivePorts.length > 0) {
      if (opts.instancesExplicit) {
        stopPorts = extraActivePorts;
        log(`缩容：将停止多余端口 [${extraActivePorts.join(', ')}] 的实例与隧道以释放显存`);
      } else {
        log(
          `ℹ️ 检测到其他端口 [${extraActivePorts.join(', ')}] 仍有运行中的实例（本次保持不动；如需统一纳入管理请加 --instances ${targetPorts.length + extraActivePorts.length}，或加 --restart-server 重置为单实例）`
        );
      }
    }
  }

  // 3) 执行必要的远端启停操作
  let launched = { server_pids: {}, tunnel_pids: {}, tunnel_urls: {} };
  if (killAll || serverPortsToStart.length > 0 || tunnelPortsToStart.length > 0 || stopPorts.length > 0) {
    if (reusedByPort.size > 0) {
      log(
        `复用已健康的端口 [${Array.from(reusedByPort.keys()).join(', ')}]，补充启动 server=[${serverPortsToStart.join(',')}] tunnel=[${tunnelPortsToStart.join(',')}]`
      );
    }
    launched = await startRemoteServices(colab, opts, {
      serverPorts: serverPortsToStart,
      tunnelPorts: tunnelPortsToStart,
      stopPorts,
      killAll,
    });
  } else {
    log(`✅ 全部 ${targetPorts.length} 个目标实例与公网隧道均已健康，无需重复安装或重启！`);
  }

  // 4) 组装实例列表并验收所有未复用实例的公网 /health
  const instances = targetPorts.map((port, idx) => {
    const reused = reusedByPort.get(port);
    const tunnelUrl = reused?.tunnelUrl || launched.tunnel_urls?.[String(port)] || '';
    if (!tunnelUrl) {
      throw new Error(`未能从 /content/cloudflared-${port}.log 提取到端口 ${port} 的 trycloudflare 公网地址`);
    }
    if (!reused) {
      log(`[实例 #${idx + 1} | 端口 ${port}] 公网隧道已分配: ${tunnelUrl}`);
    }
    return {
      index: idx + 1,
      port,
      tunnelUrl,
      health: reused?.health || null,
    };
  });

  await waitForHealth(colab, instances, opts);

  saveState({
    runtimeName: rt.name,
    gpu: opts.gpu,
    model: opts.model,
    tunnelUrl: instances[0].tunnelUrl,
    tunnelUrls: instances.map((it) => it.tunnelUrl),
    instances: instances.map((it) => ({
      index: it.index,
      port: it.port,
      tunnelUrl: it.tunnelUrl,
      engine: it.health?.json?.engine || null,
      arch_name: it.health?.json?.arch_name || null,
      kv_backend: it.health?.json?.kv_backend || null,
    })),
    updatedAt: new Date().toISOString(),
  });

  printReadySummary({ rt, overview, instances, opts });
}

main().catch((err) => {
  console.error(`\n❌ 执行失败: ${err?.message || err}`);
  process.exit(1);
});
