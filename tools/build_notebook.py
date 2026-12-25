"""Build a portable molab notebook from the project source and diagnostic data."""
import base64
import io
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "PROTOCOL.md", "control.json", "requirements.txt",
         "src/train.py", "src/measure.py", "src/analyze.py", "src/study.py", "src/knowledge.py",
         "src/summarize.py", "src/arcadia_eval.py", "src/patch_checks.py", "src/checkpoint_store.py",
         "src/run_phase.py", "resume_matched.py", "vendor/arcadia/dispatch_v1.py",
         "vendor/arcadia/ATTRIBUTION.md", "data/panel.jsonl", "data/key.jsonl", "data/README.md"]
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for name in FILES:
        info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, (ROOT / name).read_bytes())
payload = base64.b85encode(buffer.getvalue()).decode("ascii")
lines = "\n".join("    " + repr(s) for s in textwrap.wrap(payload, 100, break_on_hyphens=False))
template = '''import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Erased or Suppressed? — Value Retention

    This notebook contains a portable copy of the private study code.
    Configure `HF_TOKEN` and `VALUE_RETENTION_STORE=hf://datasets/<owner>/<repo>` in MoLab Secrets
    before running storage checks or training. Never paste credentials into cells or Git.
    Choose an action explicitly. Full training uses GPU time and runs one phase at a time.
    """)
    return


@app.cell
def _():
    import base64
    import io
    from pathlib import Path
    import zipfile
    root = Path.cwd() / "value-retention"
    bundle = (
PAYLOAD
    )
    root.mkdir(exist_ok=True)
    # Refresh bundled code/data files when bytes differ; never touch outputs/ or results/.
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(bundle))) as archive:
        for entry in archive.infolist():
            target = root / entry.filename
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError("Invalid bundle path")
            content = archive.read(entry)
            if not target.exists() or target.read_bytes() != content:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    return (root,)


@app.cell
def _(mo):
    action = mo.ui.dropdown(
        [
            "Inspect GPU",
            "Install dependencies",
            "Preflight + Storage check",
            "Recovery smoke test",
            "Run Phase 1 (Model A)",
            "Diagnose Model C",
            "Study status",
        ],
        value="Inspect GPU", label="Action").form(submit_button_label="Run selected action")
    action
    return (action,)


@app.cell
def _(action, root):
    import json
    import os
    import subprocess
    import sys
    output = root / "outputs"
    status_file = root / "results" / "RUN_STATUS.json"
    phase_map = {
        "Preflight + Storage check": ("preflight", ["src/run_phase.py", "--phase", "preflight"]),
        "Recovery smoke test": ("smoke-recovery", ["src/run_phase.py", "--phase", "smoke-recovery", "--seed", "42"]),
        "Run Phase 1 (Model A)": ("phase-A", ["src/run_phase.py", "--phase", "A", "--seed", "42"]),
        "Diagnose Model C": ("diagnose-C", ["src/run_phase.py", "--phase", "diagnose-C"]),
    }
    if action.value in phase_map:
        tag, cmd = phase_map[action.value]
        if not os.environ.get("VALUE_RETENTION_STORE"):
            raise ValueError("Configure VALUE_RETENTION_STORE in MoLab Secrets before starting.")
        if not os.environ.get("VALUE_RETENTION_STORE", "").startswith("hf://") and not os.environ.get("HF_TOKEN"):
            raise ValueError("Configure private storage credentials before starting.")
        run_dir = output / "_runner" / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        pidfile = run_dir / "queue.pid"
        logfile = run_dir / "queue.log"
        alive = False
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), 0)
                alive = True
            except (ProcessLookupError, ValueError):
                pass
        if alive:
            print(f"Job {tag} is already running.")
        else:
            with logfile.open("a") as stream:
                proc = subprocess.Popen([sys.executable, *cmd],
                                        cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            pidfile.write_text(str(proc.pid))
            print(f"Started {tag}. PID:", proc.pid, "Log:", logfile)
    elif action.value == "Study status":
        print(status_file.read_text() if status_file.exists() else "No RUN_STATUS.json yet.")
        runner_root = output / "_runner"
        if runner_root.exists():
            for log in sorted(runner_root.glob("*/queue.log")):
                print(f"--- {log.parent.name} ---")
                print(log.read_text(errors="replace")[-4000:])
    elif action.value is not None:
        commands = {
            "Inspect GPU": ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            "Install dependencies": [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        }
        result = subprocess.run(commands[action.value], cwd=root, capture_output=True, text=True)
        print("Exit code:", result.returncode)
        print((result.stdout + result.stderr)[-12000:])
    else:
        print("No action started.")
    return


if __name__ == "__main__":
    app.run()
'''
dest = ROOT / "notebooks/value_retention.py"
dest.parent.mkdir(exist_ok=True)
dest.write_text(template.replace("PAYLOAD", lines), encoding="utf-8")
print(dest)
