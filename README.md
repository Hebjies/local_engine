# Running Claude Code Locally on AMD GPUs (Arch Linux Guide)

This guide covers how to set up Claude Code locally on Arch Linux using an AMD GPU (RX 9070 XT) and `llama.cpp` with ROCm acceleration.

## System Hardware Profile

* **GPU:** AMD Radeon RX 9070 XT (16GB VRAM)
* **CPU:** AMD Ryzen 5 9600X (6 cores / 12 threads)
* **RAM:** 32GB DDR5 @ 6000MHz
* **OS:** Arch Linux [Linux 7.1.8-arch1-3]
* **Model:** Qwen 3.8 27B (`Qwen3.8-27B-Q3_K_M.gguf` stored at `llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf`)

---

## System Architecture & Data Flow

```mermaid
graph TD
    A[Terminal 3: Claude Code CLI] -->|1. Anthropic API Request| B[Terminal 1: LiteLLM Proxy Port 4000]
    B -->|2. Translates to OpenAI API| C[Terminal 2: llama-server Engine Port 8080]
    C -->|3. Offloads 45 Model Layers| D[AMD RX 9070 XT 16GB VRAM]
    C -->|4. Context KV Cache Spillover| E[32GB DDR5 System RAM @ 6000MHz]
```

```
+-------------------------------------------------------------------------------+
|                             Terminal Workspace Layout                         |
+---------------------------------------+---------------------------------------+
|  Terminal 1: LiteLLM Proxy            |  Terminal 2: llama-server Engine      |
|  $ litellm --config config.yaml       |  $ ./llama-server -m Qwen-27B.gguf    |
|  [Port 4000: Ready]                   |  [Port 8080: Ready]                   |
+---------------------------------------+---------------------------------------+
|  Terminal 3: Claude Code CLI Interface                                       |
|  $ claude --model claude-3-5-sonnet-20241022                                  |
|  > Ready for commands...                                                     |
+-------------------------------------------------------------------------------+
```

---

## Memory Distribution

```
+------------------------------------------------------------------------------+
|                        GPU VRAM vs System RAM Allocation                     |
+-------------------------------------+----------------------------------------+
| AMD RX 9070 XT (16GB VRAM)          | System RAM (32GB DDR5 @ 6000MHz)       |
| +---------------------------------+ | +------------------------------------+ |
| | Model Weights (45 GPU Layers)   | | | Expanded Context & KV Cache        | |
| | Uses ~12.5GB to 13.5GB VRAM     | | | (Used in 2-Agent & 3-Agent modes) | |
| +---------------------------------+ | +------------------------------------+ |
+-------------------------------------+----------------------------------------+
```

---

## Build Pipeline Overview

```mermaid
graph LR
    A[1. Pacman Packages] --> B[2. Download Models via HF CLI]
    B --> C[3. Clone llama.cpp or Install via AUR]
    C --> D[4. Export ROCm PATH]
    D --> E[5. CMake with HIP]
    E --> F[6. Build 12 Threads]
    F --> G[7. Test GPU Binary]
```

---

## Step 1: Install Required Linux Packages

Run this command to install the AMD ROCm SDK, compilers, and tools:

```bash
sudo pacman -S rocm-hip-sdk hipblas rocblas hip-runtime-amd python-pipx cmake git gcc
```

Add your user to the `render` and `video` groups so you can access the GPU without root privileges:

```bash
sudo usermod -aG render,video $USER
```

Log out of your desktop session and log back in for group membership to update.

---

## Step 2: Download Model Weights (HuggingFace CLI)

Install the HuggingFace CLI tool using either `pipx` or a Python virtual environment:

### Method A: Using pipx (Recommended on Arch)
```bash
sudo pacman -S python-pipx
pipx ensurepath
pipx install "huggingface_hub[cli]"
```

### Method B: Using Python venv
```bash
python -m venv ~/.llm-env
source ~/.llm-env/bin/activate
pip install -U "huggingface_hub[cli]"
```

### Download Model Files

```bash
# For GGUF quantized models (e.g., Qwen2.5-Coder 32B Q4_K_M):
hf download bartowski/Qwen2.5-Coder-32B-Instruct-GGUF --include "*Q4_K_M.gguf*" --local-dir ./models

# For official raw weights (SafeTensors):
hf download Qwen/Qwen3.6-35B-A3B --local-dir ./models
```

---

## Step 3: Get llama.cpp for AMD ROCm

You can either clone and compile `llama.cpp` manually (recommended for custom flags), or install the pre-packaged ROCm build from the Arch AUR.

### Option 1: Clone and Compile from Source (Recommended)

```bash
cd ~
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# Clean previous build artifacts if re-building
rm -rf build

# Export ROCm binaries to system PATH
export PATH=/opt/rocm/bin:$PATH
```

Configure CMake with ROCm/HIP paths:

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx1200;gfx1201" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_FLAGS="-I/opt/rocm/include" \
  -DCMAKE_C_FLAGS="-I/opt/rocm/include" \
  -DCMAKE_HIP_FLAGS="-I/opt/rocm/include" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/rocm/lib -L/opt/rocm/lib64" \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/rocm/lib -L/opt/rocm/lib64"
```

```
+-------------------+-----------------------------------+
| GPU Architecture  | AMDGPU_TARGETS Flag Value         |
+-------------------+-----------------------------------+
| RX 9000 (RDNA4)   | gfx1200;gfx1201                   |
| RX 7000 (RDNA3)   | gfx1100                           |
| RX 6000 (RDNA2)   | gfx1030                           |
+-------------------+-----------------------------------+
```

Compile using 12 threads for the Ryzen 5 9600X:

```bash
cmake --build build --config Release -j 12
```

### Option 2: Install via Arch AUR (yay / paru)

If you prefer using an AUR helper instead of manual compilation:

```bash
yay -S llama.cpp-hip
# or using paru:
paru -S llama.cpp-hip
```

### Verify GPU Acceleration

Run a test prompt:

```bash
HSA_OVERRIDE_GFX_VERSION=12.0.0 LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 ./build/bin/llama-cli \
  -m llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf \
  -ngl 99 \
  -p "You are a helpful AI assistant. Question: Why is Linux great? Answer:" \
  -n 128
```

If text generates without "no usable GPU found" warnings, your GPU configuration is correct.

---

## Step 4: Install & Configure LiteLLM

Install LiteLLM with `pipx`:

```bash
sudo pacman -S python-pipx
pipx install 'litellm[proxy]'
pipx runpip litellm install -U "fastapi<0.140.0"
```

Create `~/litellm_config.yaml`:

```bash
cat << 'EOF' > ~/litellm_config.yaml
model_list:
  - model_name: claude-3-5-sonnet-20241022
    litellm_params:
      model: openai/qwen-27b
      api_base: http://127.0.0.1:8080/v1
      api_key: sk-local
EOF
```

---

## Step 5: (Optional) Worker Agent Definition

Create the subagent file for worker tasks:

```bash
mkdir -p ~/.claude/agents
nano ~/.claude/agents/scoped-worker.md
```

File content:

```markdown
---
name: scoped-worker
description: Execution agent for specific file edits.
tools: Read, Bash, Edit
---
You are a strictly scoped execution worker.

Rules:
1. Read only assigned files.
2. Make requested changes precisely.
3. Run tests via Bash if instructed.
4. Return a summary of lines modified.
```

---

## Step 6: Runtime Workflow

```
+-----------------------------------------------------------------------------+
|                         Agent Mode Comparison Chart                         |
+---------------+-------------------+------------------+----------------------+
| Mode          | Max Subagents     | Context Size     | Primary Memory       |
+---------------+-------------------+------------------+----------------------+
| 1 Agent       | 0 subagents       | 131,072 tokens   | 16GB VRAM            |
| 2 Agents      | 1 worker agent    | 262,144 tokens   | VRAM + System RAM    |
| 3 Agents      | 3 worker agents   | 393,216 tokens   | VRAM + System RAM    |
+---------------+-------------------+------------------+----------------------+
```

Open 3 terminal windows.

### Terminal 1: LiteLLM Proxy

```bash
litellm --config ~/litellm_config.yaml --port 4000
```

### Terminal 2: llama-server Engine

#### 1 Agent Mode
```bash
./build/bin/llama-server -m llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf \
  --port 8080 \
  --ctx-size 131072 \
  --parallel 1 \
  --n-gpu-layers 45 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv q8_0 \
  -b 4096 \
  -ub 4096
```

#### 2 Agents Mode
```bash
./build/bin/llama-server -m llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf \
  --port 8080 \
  --ctx-size 262144 \
  --parallel 2 \
  --cont-batching \
  --n-gpu-layers 45 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv q8_0 \
  -nkvo \
  -b 4096 \
  -ub 4096
```

#### 3 Agents Mode
```bash
./build/bin/llama-server -m llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf \
  --port 8080 \
  --ctx-size 393216 \
  --parallel 3 \
  --cont-batching \
  --n-gpu-layers 45 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv q8_0 \
  -nkvo \
  -b 4096 \
  -ub 4096
```

Wait until output displays: `llama_server: listening on http://127.0.0.1:8080`

### Terminal 3: Claude Code CLI

#### For 1 Agent Mode
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:4000"
export ANTHROPIC_API_KEY="sk-ant-dummy-key"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_MAX_SUBAGENTS=0

claude --model claude-3-5-sonnet-20241022
```

#### For 2 Agents Mode
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:4000"
export ANTHROPIC_API_KEY="sk-ant-dummy-key"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_MAX_SUBAGENTS=1

claude --model claude-3-5-sonnet-20241022
```

#### For 3 Agents Mode
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:4000"
export ANTHROPIC_API_KEY="sk-ant-dummy-key"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_MAX_SUBAGENTS=2

claude --model claude-3-5-sonnet-20241022
```

---

## Troubleshooting Reference

```
+---------------------------------------+-------------------------------------------------------+
| Error Symptom                         | Solution Path                                         |
+---------------------------------------+-------------------------------------------------------+
| "no usable GPU found"                 | Re-build with -DGGML_HIP=ON & check render group.     |
| "hip/hip_fp16.h file not found"        | Pass -DCMAKE_CXX_FLAGS="-I/opt/rocm/include".         |
| "unable to find library -lamdhip64"   | Pass -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/rocm/lib".   |
| VRAM Out-of-Memory Crash              | Lower --ctx-size or set --n-gpu-layers to 40.        |
+---------------------------------------+-------------------------------------------------------+
```
