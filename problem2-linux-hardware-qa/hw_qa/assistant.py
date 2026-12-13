"""Multi-turn Hardware Q&A Assistant with strict tool grounding and follow-up handling."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

from hw_qa.tools import TOOL_SCHEMAS, HardwareToolkit

SYSTEM_PROMPT = """You are a local Linux Hardware Q&A Assistant.
Rules:
1. NEVER guess or invent hardware specifications. Always call the appropriate inspection tool first.
2. Only state facts present in the structured tool output.
3. If a tool returns a permission_denied warning (e.g., dmidecode needs root) or a field is null, explicitly say "I don't know" for that specific detail and explain what permission or tool is missing.
4. Keep answers concise, accurate, and in plain language."""


class HardwareAssistant:
    """Conversational assistant that routes hardware questions to allow-listed inspection tools."""

    def __init__(self, toolkit: HardwareToolkit, *, provider: str = "auto") -> None:
        self.toolkit = toolkit
        self.provider = provider
        self.history: list[dict[str, str]] = []
        self.last_topic: str | None = None

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})

        # Optional local Ollama or OpenAI tool-calling loop
        if self._should_use_openai():
            answer = self._ask_openai(question)
        elif self._should_use_ollama():
            answer = self._ask_ollama(question)
        else:
            answer = self._ask_offline_grounded(question)

        self.history.append({"role": "assistant", "content": answer})
        return answer

    def _should_use_openai(self) -> bool:
        if self.provider == "offline":
            return False
        return self.provider == "openai" or (self.provider == "auto" and bool(os.getenv("OPENAI_API_KEY")))

    def _should_use_ollama(self) -> bool:
        if self.provider == "offline":
            return False
        return self.provider == "ollama" or (self.provider == "auto" and bool(os.getenv("OLLAMA_MODEL")))

    def _ask_openai(self, question: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history]
        try:
            for _ in range(3):
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "temperature": 0.0, "messages": messages, "tools": TOOL_SCHEMAS},
                    timeout=15.0,
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return (msg.get("content") or "").strip()
                messages.append(msg)
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    result = self.toolkit.dispatch(name)
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})
        except requests.RequestException:
            pass
        return self._ask_offline_grounded(question)

    def _ask_ollama(self, question: str) -> str:
        base_url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.1")
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history]
        try:
            for _ in range(3):
                resp = requests.post(
                    f"{base_url}/api/chat",
                    json={"model": model, "stream": False, "messages": messages, "tools": TOOL_SCHEMAS},
                    timeout=20.0,
                )
                resp.raise_for_status()
                msg = resp.json().get("message", {})
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return (msg.get("content") or "").strip()
                messages.append(msg)
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    result = self.toolkit.dispatch(name)
                    messages.append({"role": "tool", "content": json.dumps(result)})
        except requests.RequestException:
            pass
        return self._ask_offline_grounded(question)

    def _detect_intent(self, question: str) -> str:
        q = question.lower()
        if any(k in q for k in ("ram", "memory", "dimm", "slot", "upgrade", "add more")):
            return "memory"
        if any(k in q for k in ("ssd", "nvme", "hdd", "disk", "drive", "storage")):
            return "storage"
        if any(k in q for k in ("gpu", "graphics", "vga", "nvidia", "amd radeon", "intel iris", "display")):
            return "gpu"
        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread", "ryzen", "intel")):
            return "cpu"
        # Handle follow-ups like "and what about the GPU?" or "how many free slots?"
        if re.search(r"\b(what about|how about|and the)\b", q) and self.last_topic:
            return self.last_topic
        return "unknown"

    def _ask_offline_grounded(self, question: str) -> str:
        intent = self._detect_intent(question)
        if intent == "unknown":
            return (
                "I don't know how to answer that from the allow-listed hardware tools. "
                "I can inspect your CPU, RAM/slots, storage (SSD/NVMe/HDD), and GPU."
            )
        self.last_topic = intent

        if intent == "memory":
            mem = self.toolkit.get_memory_info()
            if mem.total_gb is None and mem.warnings:
                return f"I don't know your RAM details. {'; '.join(mem.warnings)}"
            parts: list[str] = []
            if mem.total_slots is not None and mem.used_slots is not None and mem.total_gb is not None:
                parts.append(f"You have {mem.total_gb:g} GB installed in {mem.used_slots} of {mem.total_slots} slots.")
                if mem.max_board_capacity_gb is not None:
                    parts.append(f"The board supports up to {mem.max_board_capacity_gb:g} GB.")
                if mem.free_slots == 0:
                    parts.append("There are 0 free slots, so adding RAM requires replacing an existing stick.")
                elif mem.max_addable_gb is not None:
                    parts.append(f"You can add a stick of up to {mem.max_addable_gb:g} GB.")
            else:
                parts.append(f"You have {mem.total_gb:g} GB of RAM installed" + (f" ({mem.available_gb:g} GB currently available)." if mem.available_gb is not None else "."))
                if mem.warnings:
                    parts.append(f"I don't know the slot count or maximum board capacity: {mem.warnings[0]}")
            return " ".join(parts)

        if intent == "storage":
            st = self.toolkit.get_storage_info()
            if not st.devices:
                return f"I don't know your storage details. {'; '.join(st.warnings)}"
            lines = []
            for d in st.devices:
                model = d.model or "Unknown model"
                size = d.size or "unknown size"
                lines.append(f"{d.name} ({model}, {size}) is a {d.media_type}")
            return "Detected storage: " + "; ".join(lines) + "."

        if intent == "gpu":
            gpu = self.toolkit.get_gpu_info()
            if not gpu.gpus:
                return f"I don't know your GPU details. {'; '.join(gpu.warnings) or 'No display/3D PCI devices found.'}"
            lines = []
            for g in gpu.gpus:
                drv = f" (driver: {g.driver_in_use})" if g.driver_in_use else ""
                lines.append(f"{g.description}{drv}")
            return "Detected GPU(s): " + "; ".join(lines) + "."

        cpu = self.toolkit.get_cpu_info()
        if not cpu.model_name and cpu.logical_cpus is None:
            return f"I don't know your CPU details. {'; '.join(cpu.warnings)}"
        details = [cpu.model_name or "Unknown CPU"]
        if cpu.physical_cores is not None and cpu.logical_cpus is not None:
            details.append(f"{cpu.physical_cores} physical cores / {cpu.logical_cpus} logical CPUs")
        elif cpu.logical_cpus is not None:
            details.append(f"{cpu.logical_cpus} logical CPUs")
        if cpu.architecture:
            details.append(cpu.architecture)
        return "CPU: " + ", ".join(details) + "."
