# Problem 2: A Hardware Q&A Assistant for Your Linux Laptop

A local-first CLI chatbot that answers plain-language questions about a Linux laptop's hardware by calling read-only, allow-listed system-inspection tools and normalizing their outputs.

## Architecture & Design Decisions

### 1. Safety First (`hw_qa/safety.py`)
- **No arbitrary shell execution**: `subprocess.run(..., shell=False)` with an explicit `ALLOWED_COMMANDS` map (`binary -> exact allowed argument tuples`). Path-qualified binaries (e.g. `/tmp/lscpu`) and unlisted flags are rejected with `SecurityPolicyError`.
- **Restricted file reads**: `/proc` and `/sys` reads are validated against `ALLOWED_READ_PREFIXES` and `ALLOWED_PROC_FILES`, blocking `..` traversal, null bytes, and symlinks escaping `/proc` or `/sys`.
- **Resource caps**: 3-second timeout and 256 KB output cap per call.

### 2. Permissions (`dmidecode` vs unprivileged tools)
- `free -b` and `/proc/meminfo` work without root and provide total/available RAM.
- `dmidecode -t memory` requires root (`/dev/mem`). When `permission_denied` is returned, `HardwareToolkit.get_memory_info()` **never guesses** slot counts or max board capacity — it attaches a structured warning and the assistant explicitly says *"I don't know the slot count or maximum board capacity"* and explains why.

### 3. Structured Parsing & Portability (`hw_qa/parsers.py`, `hw_qa/tools.py`)
- Normalizes `lscpu -J` (with `/proc/cpuinfo` fallback), `free -b` (with `/proc/meminfo` fallback), `dmidecode -t memory`, `lsblk -J`, and `lspci -nnk` into typed Pydantic models (`CPUInfo`, `MemoryInfo`, `StorageInfo`, `GPUInfo`).
- Includes `FixtureExecutor` for deterministic testing and demos on any OS (including macOS).

### 4. Privacy & Accuracy (`hw_qa/assistant.py`)
- **Privacy**: Supports local **Ollama** (`OLLAMA_MODEL`), an **offline deterministic grounded mode** (zero data leaves the machine), or **OpenAI** (`OPENAI_API_KEY`).
- **Anti-hallucination**: Answers are strictly grounded in parsed tool fields; unsupported questions or missing permissions return an explicit `"I don't know"`.
- **Follow-ups**: Tracks conversation history and `last_topic` to resolve follow-ups like `"And what about the GPU?"`.

## Running & Testing

```bash
cd problem2-linux-hardware-qa
python3 -m unittest discover -s tests -v
python3 -m hw_qa.cli --demo
python3 -m hw_qa.cli --demo --no-root
```
