# Scientific Benchmark Dashboard: User & Technical Guide

This document provides complete instructions for launching, operating, verifying, and extending the Scientific Benchmark Dashboard in the Modern Hopfield QA project.

---

## 1. Quickstart & Launch Instructions

### Prerequisites
- Python 3.10+
- Virtual environment activated with project dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Launching the Dashboard Server
Start the FastAPI server:
```bash
# Windows / Linux / macOS:
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open your browser to:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

Click the **Scientific Benchmarks** nav item in the sidebar (or press navigation button) to open the dashboard.

---

## 2. Enabling the Benchmark Runner

By default, the benchmark execution runner is disabled for security to prevent unauthorized execution or unintended hardware consumption.

To enable the runner on your local machine:

### Windows (PowerShell):
```powershell
$env:BENCH_RUNNER_ENABLED = "1"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Windows (Command Prompt):
```cmd
set BENCH_RUNNER_ENABLED=1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Linux / macOS (Bash / Zsh):
```bash
export BENCH_RUNNER_ENABLED=1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Security Boundaries
- **Localhost Whitelist:** The runner endpoint only accepts requests originating from `127.0.0.1`, `localhost`, or `::1`. Remote requests receive an immediate `403 Forbidden`.
- **CLI Argument Whitelist:** Executed commands are strictly validated against a strict CLI flag whitelist (`--preset`, `--datasets`, `--methods`, `--k-values`, `--seed`, `--output-dir`, `--progress-file`, `--n-queries`). Arbitrary shell commands are rejected.
- **Single-Flight Lockfile:** `results/runner.lock` prevents concurrent runs from clobbering CPU or GPU resources.

---

## 3. Runner Presets & Verification Gates

The runner provides three pre-configured operating modes:

| Preset | Target Data | Estimated Runtime | Description & Gate Rule |
| :--- | :--- | :--- | :--- |
| **`self_test`** | Synthetic toy corpus | ~0.04s | Immediate health check with hashing embedder. Validates IPC, output schemas, progress logging, and status codes. |
| **`smoke`** | First 50 test queries | ~15–30s | Subset replay over cached embeddings. **Gate Check:** `PASS` if 0 discordant queries vs. reference run. |
| **`full`** | 200 dev / 300 test | ~2–5 min | Full replication of benchmark evaluation. **Gate Check:** `PASS` if $\| \text{All@10} - \text{Reference} \| \le 0.5\text{ pt}$. |

---

## 4. 100% Offline Integrity & Vendored Assets

The benchmark dashboard operates with **zero external HTTP/HTTPS network dependencies**:
- **Math Rendering:** KaTeX JS and CSS are vendored locally in `static/vendor/katex.min.js` and `static/vendor/katex.min.css` with local WOFF2 font files.
- **Charts:** Plotly is vendored in `static/vendor/plotly.min.js`.
- **Markdown:** Marked is vendored in `static/vendor/marked.min.js`.
- **Diagrams:** Mermaid is vendored in `static/vendor/mermaid.min.js`.
- **Static Snapshot:** `results/benchmark_snapshot.html` can be opened in any browser with networking disabled.

To regenerate the static offline snapshot:
```bash
python scripts/generate_static_snapshot.py
```

---

## 5. Provenance Tracking & Data Integrity

**Strict Project Rule:** Zero hardcoded benchmark results exist in the UI codebase (`static/*.html`, `static/*.js`, and API presentation code).

Every number, confidence interval, p-value, and verdict is loaded dynamically from saved reference artifacts:
- `results/registry.json`: Master index of all 20 benchmark studies.
- `results/reranked_phase3_results.json`: Final evaluated models and formal claims.
- `results/calibration.json`: Machine-specific CPU latency measurements.
- `results/runner_history.json`: Historical log of all user benchmark executions.

Every table displays:
- Source file path
- Git commit hash of the artifact
- Query count ($N_{\text{dev}}=200$, $N_{\text{test}}=300$)
- Reference vs. User Run provenance tags

---

## 6. Windows & Linux Troubleshooting

### Issue: PyTorch Import Delay on Windows
- **Symptom:** First query execution or test run takes ~5 seconds before starting.
- **Explanation:** Initializing PyTorch and SentenceTransformers on Windows imports numerous C-extensions (`torch_python.dll`).
- **Remedy:** Lazy initialization is enabled across the dashboard; startup of other routes remains instant (< 0.1s). Subsequent queries execute in under 130 ms.

### Issue: Runner shows "Runner Disabled" in UI
- **Symptom:** UI displays amber banner *"Runner Disabled by Configuration"*.
- **Fix:** Ensure environment variable `BENCH_RUNNER_ENABLED=1` is set in the shell before starting Uvicorn.

### Issue: Concurrency Lockfile Stale
- **Symptom:** UI displays *"Runner Busy: Run ... is already running"*.
- **Fix:** If a process terminated abruptly without releasing the lock, delete `results/runner.lock` manually or call the `/api/benchmarks/runner/cancel/{run_id}` endpoint.

---

## 7. Automated Dashboard Verification

To verify all 9 core dashboard guarantees automatically:
```bash
python scripts/verify_dashboard.py
```
This script tests:
1. Benchmark registry completeness (20/20 files present).
2. No hard-coded result numbers in UI files.
3. Claim verdicts reproduced exactly from JSON.
4. Mathematical formulation & Proposition 2.1 equivalence.
5. Offline mode (0 external URLs in snapshot).
6. Runner self-test, progress, cancellation, whitelist, and locking.
7. Replication gates (identical run PASSES, perturbed run FAILS).
8. Static snapshot offline portability.
9. Resilience to missing optional user run files.
