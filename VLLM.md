# vllm 部署 — Qwen3-Coder-30B-A3B-Instruct

给 `cpk-gen-openai` 提供 OpenAI 兼容 endpoint. MoE 30B 总参 / 3B 激活,
推理快、显存中等.

## 安装

```bash
pip install vllm
# 昇腾 NPU 装 vllm-ascend (替代 cuda 版)
pip install vllm-ascend
```

## 下载模型 (ModelScope, 国内速度优于 HuggingFace)

```bash
pip install modelscope
mkdir -p /data/models && cd /data/models
modelscope download --model Qwen/Qwen3-Coder-30B-A3B-Instruct --local_dir Qwen3-Coder-30B-A3B-Instruct
```

也可 huggingface-cli download. 路径自选, 下面用 `/data/models/Qwen3-Coder-30B-A3B-Instruct`.

## 启动 (后台 + 日志)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 昇腾 NPU 必做

nohup vllm serve /data/models/Qwen3-Coder-30B-A3B-Instruct \
    --served-model-name qwen3-coder \
    --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    > /var/log/vllm-qwen.log 2>&1 &
disown
```

关键参数:

| 参数 | 推荐 | 说明 |
|---|---|---|
| `--served-model-name` | `qwen3-coder` | `cpk-gen-openai --model` 要传同名 |
| `--tensor-parallel-size` | `1` 单卡; 多卡分张量并行写 `2/4/8` | 30B MoE 单卡 64G+ 显存够; 多卡更快 |
| `--max-model-len` | `32768` | 算子 prompt + 输出 < 32K 通常足够; OOM 就降 |
| `--gpu-memory-utilization` | `0.9` | KV cache 显存占比上限 |

(NPU 上 `--gpu-memory-utilization` 实际控制 NPU 显存, vllm-ascend 沿用同名参数.)

## 验证 endpoint

```bash
# 1. 等启动完成 (首次加载模型 1-3 分钟)
tail -f /var/log/vllm-qwen.log
# 看到 "Uvicorn running on http://0.0.0.0:8000" 即就绪

# 2. curl 测一发
curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-coder","messages":[{"role":"user","content":"hi"}]}' | head
```

## 配合 cpk-gen-openai 跑

```bash
cd /path/to/cann-prompt-kit
export OPENAI_BASE_URL=http://<vllm-host>:8000/v1
export OPENAI_API_KEY=EMPTY
cpk-gen-openai --ops sigmoid --model qwen3-coder
```

跨机部署改 `<vllm-host>` 为 vllm 机器 IP / 域名.

## 关停

```bash
pgrep -f "vllm serve" | xargs -r kill -9
```

## 常见错

**`KeyError: 'qwen3_moe'` / `unsupported model architecture`**
→ vllm 版本太旧, 升级 `pip install -U vllm` (Qwen3 系列需要较新版本).

**显存 OOM**
→ 降 `--max-model-len` 或 `--gpu-memory-utilization`; 单卡装不下就上 `--tensor-parallel-size 2`.

**`cpk-gen-openai` 报 `Connection refused`**
→ vllm 没起 / 端口对不上 / 跨机防火墙没开 8000.

**`cpk-gen-openai` 报 `model 'xxx' not found`**
→ `--model` 必须等于 vllm `--served-model-name`.
