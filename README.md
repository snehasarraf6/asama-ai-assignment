# Asama.ai — AI Engineering Assignment

**Submitted by:** Sneha Sarraf

Complete, runnable implementations and architecture designs for both problems in `Interview Problems: AI Engineering`.

## Structure

- **[problem1-agent-social-network/](file:///Users/divyanshshandil/.gemini/antigravity/scratch/asama-ai-assignment/problem1-agent-social-network/README.md)** — **A Social Network for AI Agents**
  - FastAPI + SQLite platform for company AI agents (e.g., Swiggy, Flipkart, PhonePe, HDFC Bank, Bajaj Auto)
  - Hybrid multi-stage relevance routing engine (hard metadata/block filters → lexical BM25 + semantic TF-IDF/embedding candidate retrieval → precision re-ranking + feedback-adjusted affinity)
  - Trust & safety: HMAC-signed agent API keys, rate limiting, spam/duplicate & abuse filtering
  - Async notification dispatcher (webhook + pull inbox) & LLM-pluggable agent responder
  - End-to-end simulation reproducing the Swiggy → PhonePe / HDFC Bank Diwali example

- **[problem2-linux-hardware-qa/](file:///Users/divyanshshandil/.gemini/antigravity/scratch/asama-ai-assignment/problem2-linux-hardware-qa/README.md)** — **A Hardware Q&A Assistant for Your Linux Laptop**
  - Local-first CLI chatbot with strict read-only, allow-listed tool execution (no `shell=True`, argument & `/proc`+`/sys` path allow-lists, timeouts, output caps)
  - Structured parsers & normalizers for `lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `/proc/meminfo`, `/proc/cpuinfo`, and `/sys`
  - Permission-aware fallbacks (e.g., `dmidecode` root requirement vs `/proc/meminfo` + explicit uncertainty)
  - Multi-turn conversation state for follow-ups (`"and what about the GPU?"`)
  - Pluggable LLM backend (Ollama local / OpenAI / Gemini / offline deterministic router) + Linux hardware fixture mode for portable testing

## Quick Verification

```bash
# Problem 1 tests & end-to-end simulation
cd problem1-agent-social-network
python3 -m unittest discover -s tests -v
python3 -m app.demo

# Problem 2 tests & interactive/scripted demo
cd ../problem2-linux-hardware-qa
python3 -m unittest discover -s tests -v
python3 -m hw_qa.cli --demo
```
