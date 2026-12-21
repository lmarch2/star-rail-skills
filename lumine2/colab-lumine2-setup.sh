#!/usr/bin/env bash
# Google Colab (G4 SM120 / H100 SM90) 一键搭建与启动 Lumine 2 服务端脚本
# 用法:
#   bash colab-lumine2-setup.sh [LumineResearch/Lumine2 | LumineResearch/Lumine2-EN]
#   bash colab-lumine2-setup.sh --start [LumineResearch/Lumine2]
set -euo pipefail

AUTO_START=0
MODEL_REPO=""
for arg in "$@"; do
  case "$arg" in
    --start)
      AUTO_START=1
      ;;
    -h|--help)
      echo "用法: bash $0 [--start] [LumineResearch/Lumine2 | LumineResearch/Lumine2-EN]"
      echo "环境变量: WORK_DIR=/content/Lumine2 MODEL_DIR=/content/models/<name> PORT=8000 IDLE_RESET_SECS=3600"
      exit 0
      ;;
    *)
      if [[ -z "$MODEL_REPO" ]]; then
        MODEL_REPO="$arg"
      fi
      ;;
  esac
done

MODEL_REPO="${MODEL_REPO:-LumineResearch/Lumine2}"
WORK_DIR="${WORK_DIR:-/content/Lumine2}"
MODEL_DIR="${MODEL_DIR:-/content/models/$(basename "$MODEL_REPO")}"
PORT="${PORT:-8000}"
IDLE_RESET_SECS="${IDLE_RESET_SECS:-3600}"

echo "=== [1/5] 检查 GPU、驱动与系统 ==="
nvidia-smi
grep -E '^(NAME|VERSION_ID)=' /etc/os-release || true
df -h /content

CUDA_VER=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -n1 || true)
echo "检测到宿主机驱动最高支持 CUDA: ${CUDA_VER:-unknown}"
if [[ -n "$CUDA_VER" ]] && awk "BEGIN{exit !($CUDA_VER < 13.0)}"; then
  echo "⚠️  警告：当前 Colab 宿主机驱动支持的最高 CUDA (${CUDA_VER}) 低于 13.0，torch cu130 可能无法初始化 CUDA！"
  echo "    若后续报错，请更换机型（优先 G4 或 H100）或检查驱动版本。"
fi

echo "=== [2/5] 克隆 Lumine2 仓库 ==="
if [[ ! -d "$WORK_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/LumineResearch/Lumine2.git "$WORK_DIR"
else
  git -C "$WORK_DIR" pull --ff-only || true
fi

echo "=== [3/5] 下载模型权重 ($MODEL_REPO -> $MODEL_DIR) ==="
mkdir -p "$MODEL_DIR"
if ! command -v hf >/dev/null 2>&1; then
  pip install -q -U "huggingface_hub[cli]"
fi
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  hf download "$MODEL_REPO" --local-dir "$MODEL_DIR"
else
  echo "已存在 $MODEL_DIR/config.json，跳过下载。"
fi

echo "=== [4/5] 安装 CUDA 13.0 Toolkit / Python 3.13 / 服务端依赖 ==="
cd "$WORK_DIR/server"
# 预补 psutil（flash-attn 2.8.3 构建 metadata 依赖 psutil，官方 install.sh 漏装）
if [[ -x "$WORK_DIR/server/.venv/bin/python" ]]; then
  "$WORK_DIR/server/.venv/bin/python" -m pip install -q psutil
fi
# 将 .venv/bin 放进 PATH 以便命中 ninja 并行编译，仅编译当前 GPU 架构（避免多架构编译数十分钟）
export PATH="$WORK_DIR/server/.venv/bin:$PATH"
GPU_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]' || true)
GPU_SM=$(printf '%s' "$GPU_CAP" | tr -d '.')
if [[ -n "$GPU_SM" ]]; then
  export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-$GPU_SM}"
fi
if [[ -n "$GPU_CAP" ]]; then
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$GPU_CAP}"
fi
CPU_CORES=$(nproc 2>/dev/null || echo 8)
DEFAULT_JOBS=$(( CPU_CORES < 16 ? CPU_CORES : 16 ))
export MAX_JOBS="${MAX_JOBS:-$DEFAULT_JOBS}"
export NVCC_THREADS="${NVCC_THREADS:-4}"
echo "编译参数: TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-auto} FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS:-auto} MAX_JOBS=${MAX_JOBS} NVCC_THREADS=${NVCC_THREADS}"

# Ada SM89（如 Colab L4 / RTX 4090）：默认走免编译 portable 后端 + 原生 SM89 m16n8k32 FP8 Triton 内核
# 避免 52GB 内存机器编 flash-attn 触发 OOM，且安装时间从 30+ 分钟压缩至 ~4 分钟
USE_PORTABLE=0
if [[ "$GPU_SM" == "89" && "${FORCE_FLASH_ATTN:-0}" != "1" ]]; then
  USE_PORTABLE=1
  export ATTENTION_BACKEND="${ATTENTION_BACKEND:-portable}"
  echo "检测到 SM89 (Ada) GPU，自动启用免编译 ATTENTION_BACKEND=${ATTENTION_BACKEND} 快速安装路径..."
  if grep -q 'elif \[\[ "\$GPU_ARCH" != 120 \]\]; then' install.sh; then
    sed -i 's/elif \[\[ "\$GPU_ARCH" != 120 \]\]; then/elif [[ "$GPU_ARCH" != 120 \&\& "$GPU_ARCH" != 89 ]]; then/' install.sh
  fi
  if grep -q 'flash-attn' pyproject.toml; then
    sed -i '/flash-attn/d' pyproject.toml
  fi
fi

bash install.sh --model-path "$MODEL_DIR" || {
  echo "检测到 install.sh 首次失败，补装 psutil 后自动重试..."
  if [[ -x "$WORK_DIR/server/.venv/bin/python" ]]; then
    "$WORK_DIR/server/.venv/bin/python" -m pip install -q psutil
  fi
  bash install.sh --model-path "$MODEL_DIR"
}

if [[ "$USE_PORTABLE" -eq 1 && -f "$WORK_DIR/server/.install-cache/launch.env" ]]; then
  if ! grep -q '^export ATTENTION_BACKEND=' "$WORK_DIR/server/.install-cache/launch.env"; then
    printf 'export ATTENTION_BACKEND=%q\n' "$ATTENTION_BACKEND" >> "$WORK_DIR/server/.install-cache/launch.env"
  fi
fi

echo "=== [5/5] 安装 cloudflared（暴露 ${PORT} 端口给本地 Windows 客户端） ==="
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

if [[ "$AUTO_START" -eq 1 ]]; then
  echo "=== [启动] 后台拉起 Lumine 2 服务端与 cloudflared 隧道 ==="
  pkill -f "sash.server" 2>/dev/null || true
  pkill -f "cloudflared tunnel" 2>/dev/null || true
  sleep 1

  nohup bash "$WORK_DIR/server/start.sh" --port "$PORT" --idle-reset-secs "$IDLE_RESET_SECS" > /content/lumine2.log 2>&1 < /dev/null &
  SRV_PID=$!
  nohup cloudflared tunnel --url "http://127.0.0.1:${PORT}" > /content/cloudflared.log 2>&1 < /dev/null &
  CF_PID=$!
  echo "已启动 Lumine2 (PID=${SRV_PID}) 与 cloudflared (PID=${CF_PID})"

  TUNNEL_URL=""
  for _ in $(seq 1 30); do
    TUNNEL_URL=$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /content/cloudflared.log 2>/dev/null | head -n1 || true)
    [[ -n "$TUNNEL_URL" ]] && break
    sleep 1
  done
  echo "公网隧道地址: ${TUNNEL_URL:-等待生成中，请查看 /content/cloudflared.log}"

  echo "等待 Lumine 2 预热就绪 (http://127.0.0.1:${PORT}/health)..."
  for i in $(seq 1 90); do
    if curl -fsS -m 3 "http://127.0.0.1:${PORT}/health" | grep -q '"status":"ok"'; then
      echo "✅ Lumine 2 服务端已就绪！"
      [[ -n "$TUNNEL_URL" ]] && echo "Windows client/.env 配置: MODEL_BASE_URL=${TUNNEL_URL}"
      exit 0
    fi
    sleep 5
  done
  echo "⚠️  等待预热超时，请查看 /content/lumine2.log"
  tail -n 30 /content/lumine2.log || true
  exit 1
fi

cat <<EOF

✅ 安装完成！接下来分两步启动（或直接加 --start 参数一键启动）：

1) 启动 Lumine 2 推理服务端（监听 ${PORT} 端口，首次需预热 1~3 分钟）：
   nohup bash ${WORK_DIR}/server/start.sh --port ${PORT} --idle-reset-secs ${IDLE_RESET_SECS} > /content/lumine2.log 2>&1 < /dev/null &

2) 暴露公网临时 HTTPS 地址（给 Windows Client 的 .env 填 MODEL_BASE_URL）：
   nohup cloudflared tunnel --url http://127.0.0.1:${PORT} > /content/cloudflared.log 2>&1 < /dev/null &
   grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /content/cloudflared.log | head -n1
EOF
