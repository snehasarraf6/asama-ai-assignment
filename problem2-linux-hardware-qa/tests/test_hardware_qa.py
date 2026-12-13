"""Unit and integration tests for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import unittest

from hw_qa.assistant import HardwareAssistant
from hw_qa.safety import SecurityPolicyError, validate_command, validate_read_path
from hw_qa.tools import FixtureExecutor, HardwareToolkit


class TestSafetyPolicy(unittest.TestCase):
    def test_rejects_unlisted_commands_and_flags(self) -> None:
        with self.assertRaises(SecurityPolicyError):
            validate_command(["bash", "-c", "whoami"])
        with self.assertRaises(SecurityPolicyError):
            validate_command(["/usr/bin/lscpu"])
        with self.assertRaises(SecurityPolicyError):
            validate_command(["lscpu", "--unsafe-flag"])

    def test_allows_valid_commands(self) -> None:
        binary, args = validate_command(["lscpu", "-J"])
        self.assertEqual(binary, "lscpu")
        self.assertEqual(args, ("-J",))

    def test_rejects_path_traversal_and_non_proc_sys(self) -> None:
        with self.assertRaises(SecurityPolicyError):
            validate_read_path("/etc/passwd")
        with self.assertRaises(SecurityPolicyError):
            validate_read_path("/proc/../etc/passwd")
        with self.assertRaises(SecurityPolicyError):
            validate_read_path("/proc/self/environ")

    def test_allows_proc_meminfo_and_sys(self) -> None:
        p = validate_read_path("/proc/meminfo")
        self.assertEqual(str(p), "/proc/meminfo")
        s = validate_read_path("/sys/class/dmi/id/product_name")
        self.assertEqual(str(s), "/sys/class/dmi/id/product_name")


class TestHardwareAssistant(unittest.TestCase):
    def test_ram_upgrade_answer_with_root_dmidecode(self) -> None:
        toolkit = HardwareToolkit(FixtureExecutor(allow_dmidecode=True))
        assistant = HardwareAssistant(toolkit, provider="offline")
        ans = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("16 GB", ans)
        self.assertIn("1 of 2 slots", ans)
        self.assertIn("64 GB", ans)
        self.assertIn("32 GB", ans)

    def test_ram_non_root_never_hallucinates_slots(self) -> None:
        toolkit = HardwareToolkit(FixtureExecutor(allow_dmidecode=False))
        assistant = HardwareAssistant(toolkit, provider="offline")
        ans = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("16 GB", ans)
        self.assertIn("I don't know", ans)
        self.assertIn("root", ans.lower())

    def test_storage_gpu_cpu_and_unknown(self) -> None:
        toolkit = HardwareToolkit(FixtureExecutor(allow_dmidecode=True))
        assistant = HardwareAssistant(toolkit, provider="offline")

        nvme_ans = assistant.ask("Is my SSD NVMe?")
        self.assertIn("NVMe SSD", nvme_ans)
        self.assertIn("Samsung SSD 990 PRO", nvme_ans)

        gpu_ans = assistant.ask("And what about the GPU?")
        self.assertIn("RTX 3050 Mobile", gpu_ans)
        self.assertIn("nvidia", gpu_ans)

        cpu_ans = assistant.ask("What CPU do I have?")
        self.assertIn("AMD Ryzen 7 7840U", cpu_ans)

        unknown_ans = assistant.ask("What is my Wi-Fi password?")
        self.assertIn("I don't know", unknown_ans)


if __name__ == "__main__":
    unittest.main()
