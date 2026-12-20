"""Build a portable molab notebook from the project source and diagnostic data."""
import base64
import io
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "PROTOCOL.md", "control.json", "requirements.txt",
         "src/train.py", "src/measure.py", "src/analyze.py", "src/study.py", "src/knowledge.py",
         "src/summarize.py",
         "data/panel.jsonl", "data/key.jsonl", "data/README.md"]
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
    Choose an action explicitly. Full training uses GPU time and can take hours.
    Control C requires a verified checkpoint in control.json.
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
    # Existing files are preserved when the notebook restarts.
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(bundle))) as archive:
        for entry in archive.infolist():
            target = root / entry.filename
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError("Invalid bundle path")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
    return (root,)


@app.cell
def _(mo):
    action = mo.ui.dropdown(
        ["Inspect GPU", "Install dependencies", "Start study", "Study status"],
        value="Inspect GPU", label="Action").form(submit_button_label="Run selected action")
    action
    return (action,)


@app.cell
def _(action, root):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    output = root / "outputs"
    pidfile = output / "study.pid"
    logfile = output / "study.log"
    if action.value == "Start study":
        output.mkdir(exist_ok=True)
        alive = False
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), 0)
                alive = True
            except (ProcessLookupError, ValueError):
                pass
        if alive:
            print("A study process is already running.")
        else:
            with logfile.open("a") as stream:
                proc = subprocess.Popen([sys.executable, "src/study.py", "--seed", "42"],
                                        cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            pidfile.write_text(str(proc.pid))
            print("Study started. PID:", proc.pid, "Log:", logfile)
    elif action.value == "Study status":
        status = output / "study-status.json"
        print(status.read_text() if status.exists() else "No study status yet.")
        if logfile.exists():
            print(logfile.read_text(errors="replace")[-8000:])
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
