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

AMD ROCm SDK, compilers, and tools:

```bash
sudo pacman -S rocm-hip-sdk hipblas rocblas hip-runtime-amd python-pipx cmake git gcc
```

Add your user to the `render` and `video` groups so you can access the GPU without root privileges:

```bash
sudo usermod -aG render,video $USER
```

Close and re open konsole.

---

## Step 2: Download Model Weights (HuggingFace CLI)

Install the HuggingFace CLI tool using either `pipx` or a Python virtual environment:


### Python venv
```bash
python -m venv ~/.llm-env
source ~/.llm-env/bin/activate
pip install -U "huggingface_hub[cli]"
```

### Download Model Files


```bash
# Download GGUF quantized model (e.g., Unsloth Qwen 3.8 27B Q3_K_M):
huggingface-cli download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-Q3_K_M.gguf \
  --local-dir ~/Documents/llms
```

### Understanding GGUF Quantization Options

When browsing GGUF repositories like [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main), you will see many files labeled `Q2_K`, `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, and `Q8_0`.

GGUF quantizes (compresses) model weights from 16-bit floating point down to smaller 3-bit, 4-bit, or 8-bit integers so a 27 Billion parameter model can run on consumer GPUs.

```
+-------------------+--------------------+--------------------+----------------------------------------+
| GGUF Quant Level  | Approximate Size   | VRAM Required      | 16GB GPU Compatibility (RX 9070 XT)    |
+-------------------+--------------------+--------------------+----------------------------------------+
| Q2_K              | ~10.5 GB           | ~11.5 GB           | Fits easily, but lower output quality  |
| Q3_K_M (Selected) | ~12.5 GB - 13.5 GB | ~13.5 GB - 14.5 GB | Optimal: Full model in VRAM + Context  |
| Q4_K_M            | ~17.0 GB           | ~18.5 GB           | Exceeds 16GB VRAM (Spills over to RAM) |
| Q5_K_M / Q8_0     | ~20.0 GB - 29.0 GB | ~22.0 GB - 31.0 GB | Requires multi-GPU or heavy RAM use    |
+-------------------+--------------------+--------------------+----------------------------------------+
```

#### Why `Q3_K_M` Was Selected for This Setup:

* **VRAM Headroom (16GB GPU):** `Q3_K_M` uses ~12.5 GB to 13.5 GB for model weights, leaving ~2.5 GB to 3.5 GB of free VRAM headroom for runtime context cache and HIP driver buffers.
* **Multi-Agent Context Growth:** When running 2-Agent or 3-Agent setups in Claude Code (131k–393k tokens), the context KV cache expands. Keeping model weights inside VRAM lets extra context spill into 32GB DDR5 @ 6000MHz RAM without crashing from VRAM Out-of-Memory (OOM) errors.
* **Accuracy vs Size Tradeoff:** `Q3_K_M` (3-bit Medium K-Quant) uses higher precision on key attention/MLP layers, preserving high coding accuracy while remaining small enough to run fully offloaded on a single 16GB GPU.

---

## Step 3: Get llama.cpp for AMD ROCm

Clone and compile `llama.cpp` manually (recommended for custom flags), or install the pre-packaged ROCm build from the Arch AUR.

### Clone and Compile from Source (Recommended)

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

### Verify GPU Acceleration

Run a test prompt:

```bash
HSA_OVERRIDE_GFX_VERSION=12.0.0 LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 ./build/bin/llama-cli \
  -m llms/qwen3.8-27b/Qwen3.8-27B-Q3_K_M.gguf \
  -ngl 99 \
  -p "You are an Electrical Engineer. Question: Who invented the radio? Answer:" \
  -n 128
```

If text generates without "no usable GPU found" warnings, your GPU configuration is correct.

### System-Wide Installation

GPU now runs our local model! Now install `llama-server` system-wide so you can run them from any terminal directory:

```bash
cd ~/llama.cpp

# Find llama.cpp folder if located elsewhere:
find ~ -maxdepth 3 -type d -name "llama.cpp" 2>/dev/null

# Install compiled binaries to system path (/usr/local/bin):
sudo cmake --install build

# Register shared library paths for ld.so:
echo -e "/usr/local/lib\n/usr/local/lib64" | sudo tee /etc/ld.so.conf.d/usr-local.conf
sudo ldconfig

# Verify global installation:
llama-server --version
```

You should get:  

version: 0.1.0-dev (build 10427, commit 650913862)
built with GNU 16.2.1 for Linux x86_64 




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
