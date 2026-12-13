"""System-inspection tool registry with Live Linux and Fixture executors."""

from __future__ import annotations

import json
from typing import Any, Protocol

from hw_qa.parsers import (
    CPUInfo,
    GPUInfo,
    MemoryInfo,
    StorageInfo,
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lsblk_json,
    parse_lscpu_json,
    parse_lspci_gpus,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
)
from hw_qa.safety import CommandResult, read_allowlisted_file, run_allowlisted_command, validate_command, validate_read_path


class CommandExecutor(Protocol):
    def run(self, argv: list[str]) -> CommandResult: ...
    def read_file(self, path: str) -> CommandResult: ...


class LiveLinuxExecutor:
    """Executes allow-listed read-only commands and /proc, /sys reads on the local Linux host."""

    def run(self, argv: list[str]) -> CommandResult:
        return run_allowlisted_command(argv)

    def read_file(self, path: str) -> CommandResult:
        return read_allowlisted_file(path)


SAMPLE_FIXTURES: dict[str, str] = {
    "lscpu -J": json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "CPU(s):", "data": "16"},
                {"field": "Thread(s) per core:", "data": "2"},
                {"field": "Core(s) per socket:", "data": "8"},
                {"field": "Socket(s):", "data": "1"},
                {"field": "Model name:", "data": "AMD Ryzen 7 7840U w/ Radeon 780M Graphics"},
                {"field": "CPU max MHz:", "data": "5132.0000"},
            ]
        }
    ),
    "free -b": (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:     17179869184  5368709120  6442450944   268435456  5368709120 11811160064\n"
        "Swap:     8589934592           0  8589934592\n"
    ),
    "/proc/meminfo": "MemTotal:       16777216 kB\nMemFree:         6291456 kB\nMemAvailable:   11534336 kB\n",
    "/proc/cpuinfo": "processor\t: 0\nmodel name\t: AMD Ryzen 7 7840U w/ Radeon 780M Graphics\n",
    "dmidecode -t memory": (
        "# dmidecode 3.5\n"
        "Handle 0x0010, DMI type 16, 23 bytes\n"
        "Physical Memory Array\n"
        "\tLocation: System Board Or Motherboard\n"
        "\tUse: System Memory\n"
        "\tMaximum Capacity: 64 GB\n"
        "\tNumber Of Devices: 2\n\n"
        "Handle 0x0011, DMI type 17, 92 bytes\n"
        "Memory Device\n"
        "\tTotal Width: 64 bits\n"
        "\tSize: 16 GB\n"
        "\tLocator: DIMM 0\n"
        "\tType: DDR5\n"
        "\tSpeed: 5600 MT/s\n\n"
        "Handle 0x0012, DMI type 17, 92 bytes\n"
        "Memory Device\n"
        "\tTotal Width: Unknown\n"
        "\tSize: No Module Installed\n"
        "\tLocator: DIMM 1\n"
        "\tType: Unknown\n"
    ),
    "lsblk -J -o NAME,MODEL,TRAN,ROTA,SIZE,TYPE,MOUNTPOINT": json.dumps(
        {
            "blockdevices": [
                {
                    "name": "nvme0n1",
                    "model": "Samsung SSD 990 PRO 1TB",
                    "tran": "nvme",
                    "rota": False,
                    "size": "931.5G",
                    "type": "disk",
                    "mountpoint": None,
                    "children": [
                        {"name": "nvme0n1p1", "type": "part", "size": "512M", "mountpoint": "/boot/efi"},
                        {"name": "nvme0n1p2", "type": "part", "size": "931G", "mountpoint": "/"},
                    ],
                }
            ]
        }
    ),
    "lspci -nnk": (
        "00:02.0 VGA compatible controller [0300]: Intel Corporation Iris Xe Graphics [8086:a7a0] (rev 04)\n"
        "\tSubsystem: Lenovo Device [17aa:50b2]\n"
        "\tKernel driver in use: i915\n"
        "01:00.0 3D controller [0302]: NVIDIA Corporation GA107M [GeForce RTX 3050 Mobile] [10de:25a2] (rev a1)\n"
        "\tKernel driver in use: nvidia\n"
    ),
}


class FixtureExecutor:
    """Deterministic Linux hardware fixture executor for portable testing & demos."""

    def __init__(self, *, allow_dmidecode: bool = True, overrides: dict[str, str] | None = None) -> None:
        self.allow_dmidecode = allow_dmidecode
        self.fixtures = {**SAMPLE_FIXTURES, **(overrides or {})}

    def run(self, argv: list[str]) -> CommandResult:
        binary, args = validate_command(argv)
        key = " ".join([binary, *args])
        if binary == "dmidecode" and not self.allow_dmidecode:
            return CommandResult(
                command=[binary, *args],
                status="permission_denied",
                stderr="/dev/mem: Permission denied (must be root)",
                returncode=1,
            )
        if key in self.fixtures:
            return CommandResult(command=[binary, *args], status="ok", stdout=self.fixtures[key], returncode=0)
        return CommandResult(command=[binary, *args], status="missing_tool", stderr=f"No fixture for {key}")

    def read_file(self, path: str) -> CommandResult:
        validate_read_path(path)
        if path in self.fixtures:
            return CommandResult(command=["read", path], status="ok", stdout=self.fixtures[path], returncode=0)
        return CommandResult(command=["read", path], status="missing_tool", stderr=f"No fixture for {path}")


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_cpu_info",
            "description": "Inspect CPU model, architecture, physical cores, logical CPUs, and clock speed.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_memory_info",
            "description": "Inspect installed RAM, available RAM, DIMM slots used/free, and board max RAM capacity.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_storage_info",
            "description": "Inspect disks, SSD/NVMe vs HDD type, transport, model, size, and mountpoints.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_gpu_info",
            "description": "Inspect integrated and discrete GPUs, PCI slots, and active kernel drivers.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


class HardwareToolkit:
    """High-level normalized hardware inspection tools backed by an allow-listed CommandExecutor."""

    def __init__(self, executor: CommandExecutor) -> None:
        self.executor = executor

    def get_cpu_info(self) -> CPUInfo:
        res = self.executor.run(["lscpu", "-J"])
        if res.status == "ok":
            return parse_lscpu_json(res.stdout)

        fallback = self.executor.read_file("/proc/cpuinfo")
        if fallback.status == "ok":
            info = parse_proc_cpuinfo(fallback.stdout)
            info.warnings.append(f"lscpu -J unavailable ({res.status}); used /proc/cpuinfo fallback.")
            return info

        return CPUInfo(warnings=[f"Unable to inspect CPU: lscpu ({res.status}), /proc/cpuinfo ({fallback.status})."])

    def get_memory_info(self) -> MemoryInfo:
        sources: list[str] = []
        warnings: list[str] = []

        total_gb: float | None = None
        used_gb: float | None = None
        avail_gb: float | None = None

        free_res = self.executor.run(["free", "-b"])
        if free_res.status == "ok":
            total_gb, used_gb, avail_gb = parse_free_bytes(free_res.stdout)
            sources.append("free -b")
        else:
            mem_res = self.executor.read_file("/proc/meminfo")
            if mem_res.status == "ok":
                total_gb, avail_gb = parse_proc_meminfo(mem_res.stdout)
                sources.append("/proc/meminfo")
            else:
                warnings.append("Neither free nor /proc/meminfo could be read.")

        dmi_res = self.executor.run(["dmidecode", "-t", "memory"])
        if dmi_res.status == "ok":
            dmi = parse_dmidecode_memory(dmi_res.stdout)
            dmi.total_gb = dmi.total_gb or total_gb
            dmi.used_gb = used_gb
            dmi.available_gb = avail_gb
            dmi.source_tools = sources + dmi.source_tools
            dmi.warnings.extend(warnings)
            return dmi

        if dmi_res.status == "permission_denied":
            warnings.append(
                "dmidecode requires root privileges; DIMM slot count, free slots, and max board RAM capacity cannot be determined without sudo."
            )
        else:
            warnings.append(f"dmidecode unavailable ({dmi_res.status}); slot details unknown.")

        return MemoryInfo(
            total_gb=total_gb,
            used_gb=used_gb,
            available_gb=avail_gb,
            source_tools=sources,
            warnings=warnings,
        )

    def get_storage_info(self) -> StorageInfo:
        res = self.executor.run(["lsblk", "-J", "-o", "NAME,MODEL,TRAN,ROTA,SIZE,TYPE,MOUNTPOINT"])
        if res.status == "ok":
            return parse_lsblk_json(res.stdout)
        return StorageInfo(warnings=[f"Unable to inspect storage via lsblk ({res.status})."])

    def get_gpu_info(self) -> GPUInfo:
        res = self.executor.run(["lspci", "-nnk"])
        if res.status == "ok":
            return parse_lspci_gpus(res.stdout)
        return GPUInfo(warnings=[f"Unable to inspect GPUs via lspci ({res.status})."])

    def dispatch(self, tool_name: str) -> dict[str, Any]:
        mapping = {
            "get_cpu_info": self.get_cpu_info,
            "get_memory_info": self.get_memory_info,
            "get_storage_info": self.get_storage_info,
            "get_gpu_info": self.get_gpu_info,
        }
        if tool_name not in mapping:
            raise ValueError(f"Unknown tool: {tool_name}")
        return mapping[tool_name]().model_dump()
