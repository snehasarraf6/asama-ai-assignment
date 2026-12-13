"""CLI interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import platform
import click

from hw_qa.assistant import HardwareAssistant
from hw_qa.tools import FixtureExecutor, HardwareToolkit, LiveLinuxExecutor


@click.command()
@click.option("--demo", is_flag=True, help="Run a scripted multi-turn hardware Q&A demo using Linux fixtures.")
@click.option("--fixtures", is_flag=True, help="Use built-in Linux hardware fixtures instead of live host commands.")
@click.option("--no-root", is_flag=True, help="Simulate missing root permissions for dmidecode in fixture mode.")
@click.option(
    "--provider",
    type=click.Choice(["auto", "offline", "ollama", "openai"]),
    default="auto",
    help="LLM backend (default: auto; falls back to offline grounded mode).",
)
def main(demo: bool, fixtures: bool, no_root: bool, provider: str) -> None:
    use_fixtures = fixtures or demo or platform.system().lower() != "linux"
    executor = FixtureExecutor(allow_dmidecode=not no_root) if use_fixtures else LiveLinuxExecutor()
    toolkit = HardwareToolkit(executor)
    assistant = HardwareAssistant(toolkit, provider=provider)

    if demo:
        questions = [
            "Can I add more RAM, and how much?",
            "Is my SSD NVMe?",
            "And what about the GPU?",
            "What CPU do I have?",
        ]
        print(f"[Mode: {'Fixtures (non-root)' if no_root else 'Fixtures (full)'}]")
        for q in questions:
            print(f"\nUser: {q}")
            print(f"Assistant: {assistant.ask(q)}")
        return

    print("Linux Hardware Q&A Assistant (type 'exit' to quit)")
    if use_fixtures and not fixtures:
        print("[Note: non-Linux host detected; using Linux hardware fixtures. Pass --fixtures explicitly to silence.]")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print(f"Assistant: {assistant.ask(q)}")


if __name__ == "__main__":
    main()
