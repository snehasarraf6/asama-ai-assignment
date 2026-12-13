"""Structured parsers and normalizers for Linux hardware inspection outputs."""

from __future__ import annotations

import json
import re
from pydantic import BaseModel, Field


class CPUInfo(BaseModel):
    model_name: str | None = None
    architecture: str | None = None
    physical_cores: int | None = None
    logical_cpus: int | None = None
    sockets: int | None = None
    max_mhz: float | None = None
    source_tools: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MemorySlot(BaseModel):
    locator: str
    size_gb: float | None = None
    type: str | None = None
    speed_mts: int | None = None
    populated: bool = False


class MemoryInfo(BaseModel):
    total_gb: float | None = None
    available_gb: float | None = None
    used_gb: float | None = None
    total_slots: int | None = None
    used_slots: int | None = None
    free_slots: int | None = None
    max_board_capacity_gb: float | None = None
    max_addable_gb: float | None = None
    slots: list[MemorySlot] = Field(default_factory=list)
    source_tools: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class StorageDevice(BaseModel):
    name: str
    model: str | None = None
    transport: str | None = None
    is_nvme: bool | None = None
    rotational: bool | None = None
    media_type: str = "unknown"  # "NVMe SSD" | "SATA SSD" | "HDD" | "unknown"
    size: str | None = None
    mountpoints: list[str] = Field(default_factory=list)


class StorageInfo(BaseModel):
    devices: list[StorageDevice] = Field(default_factory=list)
    source_tools: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GPUDevice(BaseModel):
    pci_slot: str
    description: str
    vendor: str | None = None
    driver_in_use: str | None = None


class GPUInfo(BaseModel):
    gpus: list[GPUDevice] = Field(default_factory=list)
    source_tools: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def parse_lscpu_json(raw: str) -> CPUInfo:
    data = json.loads(raw)
    fields = {item.get("field", "").rstrip(":"): item.get("data") for item in data.get("lscpu", [])}
    cores_per_socket = _to_int(fields.get("Core(s) per socket"))
    sockets = _to_int(fields.get("Socket(s)")) or 1
    physical = cores_per_socket * sockets if cores_per_socket else None
    return CPUInfo(
        model_name=fields.get("Model name"),
        architecture=fields.get("Architecture"),
        physical_cores=physical,
        logical_cpus=_to_int(fields.get("CPU(s)")),
        sockets=sockets,
        max_mhz=_to_float(fields.get("CPU max MHz")),
        source_tools=["lscpu -J"],
    )


def parse_proc_cpuinfo(raw: str) -> CPUInfo:
    models = re.findall(r"^model name\s*:\s*(.+)$", raw, flags=re.MULTILINE)
    processors = re.findall(r"^processor\s*:\s*\d+", raw, flags=re.MULTILINE)
    return CPUInfo(
        model_name=models[0].strip() if models else None,
        logical_cpus=len(processors) if processors else None,
        source_tools=["/proc/cpuinfo"],
    )


def parse_free_bytes(raw: str) -> tuple[float | None, float | None, float | None]:
    for line in raw.splitlines():
        if line.lower().startswith("mem:"):
            parts = line.split()
            if len(parts) >= 7:
                total = int(parts[1]) / (1024**3)
                used = int(parts[2]) / (1024**3)
                avail = int(parts[6]) / (1024**3)
                return round(total, 2), round(used, 2), round(avail, 2)
    return None, None, None


def parse_proc_meminfo(raw: str) -> tuple[float | None, float | None]:
    mem_total_kb = _extract_kb(raw, "MemTotal")
    mem_avail_kb = _extract_kb(raw, "MemAvailable")
    total_gb = round(mem_total_kb / (1024**2), 2) if mem_total_kb is not None else None
    avail_gb = round(mem_avail_kb / (1024**2), 2) if mem_avail_kb is not None else None
    return total_gb, avail_gb


def parse_dmidecode_memory(raw: str) -> MemoryInfo:
    max_cap_gb: float | None = None
    total_slots: int | None = None
    slots: list[MemorySlot] = []

    blocks = re.split(r"\n(?=Handle 0x)", raw)
    for block in blocks:
        if "Physical Memory Array" in block:
            m_cap = re.search(r"Maximum Capacity:\s*(\d+)\s*(GB|MB|TB)", block, re.IGNORECASE)
            if m_cap:
                val = float(m_cap.group(1))
                unit = m_cap.group(2).upper()
                if unit == "MB":
                    val /= 1024.0
                elif unit == "TB":
                    val *= 1024.0
                max_cap_gb = round(val, 2)
            m_dev = re.search(r"Number Of Devices:\s*(\d+)", block)
            if m_dev:
                total_slots = int(m_dev.group(1))
        elif "\nMemory Device" in block or block.startswith("Memory Device"):
            loc_m = re.search(r"^\s*Locator:\s*(.+)$", block, re.MULTILINE)
            size_m = re.search(r"^\s*Size:\s*(.+)$", block, re.MULTILINE)
            type_m = re.search(r"^\s*Type:\s*(.+)$", block, re.MULTILINE)
            speed_m = re.search(r"^\s*Speed:\s*(\d+)\s*MT/s", block, re.MULTILINE)
            locator = loc_m.group(1).strip() if loc_m else "Unknown"
            size_str = size_m.group(1).strip() if size_m else ""
            populated = bool(size_str and "no module" not in size_str.lower())
            size_gb: float | None = None
            if populated:
                sm = re.match(r"(\d+)\s*(GB|MB)", size_str, re.IGNORECASE)
                if sm:
                    size_gb = float(sm.group(1)) / (1024.0 if sm.group(2).upper() == "MB" else 1.0)
            slots.append(
                MemorySlot(
                    locator=locator,
                    size_gb=round(size_gb, 2) if size_gb is not None else None,
                    type=type_m.group(1).strip() if type_m else None,
                    speed_mts=int(speed_m.group(1)) if speed_m else None,
                    populated=populated,
                )
            )

    if total_slots is None and slots:
        total_slots = len(slots)
    used_slots = sum(1 for s in slots if s.populated) if slots else None
    free_slots = (total_slots - used_slots) if (total_slots is not None and used_slots is not None) else None
    installed_from_dmi = round(sum(s.size_gb for s in slots if s.size_gb), 2) if slots else None

    max_addable: float | None = None
    if max_cap_gb is not None and installed_from_dmi is not None and free_slots is not None:
        if free_slots == 0:
            max_addable = 0.0
        else:
            per_slot_max = max_cap_gb / total_slots if total_slots else max_cap_gb
            remaining_cap = max(0.0, max_cap_gb - installed_from_dmi)
            max_addable = round(min(remaining_cap, per_slot_max * free_slots), 2)

    return MemoryInfo(
        total_gb=installed_from_dmi,
        total_slots=total_slots,
        used_slots=used_slots,
        free_slots=free_slots,
        max_board_capacity_gb=max_cap_gb,
        max_addable_gb=max_addable,
        slots=slots,
        source_tools=["dmidecode -t memory"],
    )


def parse_lsblk_json(raw: str) -> StorageInfo:
    data = json.loads(raw)
    devices: list[StorageDevice] = []
    for dev in data.get("blockdevices", []):
        if dev.get("type") not in ("disk", None):
            continue
        name = dev.get("name", "")
        tran = (dev.get("tran") or "").lower() or None
        rota = dev.get("rota")
        is_rotational = bool(rota) if rota is not None else None
        is_nvme = (tran == "nvme") or name.startswith("nvme")

        if is_nvme:
            media = "NVMe SSD"
        elif is_rotational is False:
            media = "SATA SSD" if tran == "sata" else "SSD"
        elif is_rotational is True:
            media = "HDD"
        else:
            media = "unknown"

        mounts: list[str] = []
        if dev.get("mountpoint"):
            mounts.append(dev["mountpoint"])
        for child in dev.get("children", []) or []:
            if child.get("mountpoint"):
                mounts.append(child["mountpoint"])

        devices.append(
            StorageDevice(
                name=name,
                model=(dev.get("model") or "").strip() or None,
                transport=tran,
                is_nvme=is_nvme,
                rotational=is_rotational,
                media_type=media,
                size=dev.get("size"),
                mountpoints=mounts,
            )
        )
    return StorageInfo(devices=devices, source_tools=["lsblk -J"])


def parse_lspci_gpus(raw: str) -> GPUInfo:
    gpus: list[GPUDevice] = []
    blocks = re.split(r"\n(?=[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])", raw.strip())
    for block in blocks:
        first_line = block.splitlines()[0] if block.splitlines() else ""
        if not any(k in first_line for k in ("VGA compatible controller", "3D controller", "Display controller")):
            continue
        slot = first_line.split(" ", 1)[0]
        desc = first_line.split(": ", 1)[1] if ": " in first_line else first_line
        vendor = None
        for v in ("NVIDIA", "AMD", "Intel"):
            if v.lower() in desc.lower():
                vendor = v
                break
        drv_match = re.search(r"Kernel driver in use:\s*(\S+)", block)
        gpus.append(
            GPUDevice(
                pci_slot=slot,
                description=desc.strip(),
                vendor=vendor,
                driver_in_use=drv_match.group(1) if drv_match else None,
            )
        )
    return GPUInfo(gpus=gpus, source_tools=["lspci -nnk"])


def _to_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(str(val).strip())
    except ValueError:
        return None


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def _extract_kb(raw: str, key: str) -> int | None:
    m = re.search(rf"^{re.escape(key)}:\s*(\d+)\s*kB", raw, flags=re.MULTILINE)
    return int(m.group(1)) if m else None
