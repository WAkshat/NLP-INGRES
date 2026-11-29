"""M3 baseline queue: every configuration once, sequentially, resumable (finished runs are skipped).

    .venv-dslm/Scripts/python scripts/dslm/m3_baselines.py

Models in 4-bit NF4 (D-31) except the Indus probe (bf16: GPT-2 Conv1D layers, 2.2 GB fits). qwen3:8b runs in Ollama
(Q4_K_M) as the larger reference; Ollama is started for those runs and stopped afterwards.
"""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv-dslm/Scripts/python.exe")
ALL = ["dev", "test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"]
RUNS = [
    ("m3_probe_indus11b_bf16_qonly", ["--backend", "hf", "--model", "makers-lab/Indus-1.1B-IT", "--quant", "bf16", "--prompt", "qonly", "--splits", "dev", "--limit", "40", "--batch", "8"]),
    ("m3_probe_qwen25c15_4bit_qonly", ["--backend", "hf", "--model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--quant", "4bit", "--prompt", "qonly", "--splits", "dev", "--limit", "40", "--batch", "8"]),
    ("m3_qwen25c15_4bit_k0", ["--backend", "hf", "--model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--quant", "4bit", "--shots", "0", "--splits", *ALL, "--batch", "8"]),
    ("m3_qwen25c15_4bit_k3", ["--backend", "hf", "--model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--quant", "4bit", "--shots", "3", "--splits", *ALL, "--batch", "8"]),
    ("m3_ollama_qwen3_8b_k0", ["--backend", "ollama", "--model", "qwen3:8b", "--shots", "0", "--splits", *ALL]),
    ("m3_ollama_qwen3_8b_k3", ["--backend", "ollama", "--model", "qwen3:8b", "--shots", "3", "--splits", *ALL]),
    ("m3_qwen3_4b_4bit_k0", ["--backend", "hf", "--model", "Qwen/Qwen3-4B", "--quant", "4bit", "--shots", "0", "--splits", "dev", "test_seen", "test_unseen", "--batch", "8"]),
    ("m3_qwen3_4b_4bit_k3", ["--backend", "hf", "--model", "Qwen/Qwen3-4B", "--quant", "4bit", "--shots", "3", "--splits", *ALL, "--batch", "4"]),
]


def ollama(up: bool):
    if up:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError("ollama did not start")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process ollama*, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"])


for name, args in RUNS:
    if (ROOT / f"experiments/dslm/runs/{name}.summary.json").exists():
        print("skip", name, flush=True)
        continue
    is_ollama = "ollama" in args
    if is_ollama:
        ollama(True)
    t0 = time.time()
    print(time.strftime("%H:%M:%S"), "start", name, flush=True)
    r = subprocess.run([PY, "scripts/dslm/evaluate.py", "--name", name, *args], cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=open(ROOT / f"experiments/dslm/runs/{name}.stderr.log", "w", encoding="utf-8"))
    if is_ollama:
        ollama(False)
    print(time.strftime("%H:%M:%S"), "done", name, "exit", r.returncode, f"{(time.time() - t0) / 60:.1f} min", flush=True)
print("ALL DONE", flush=True)
