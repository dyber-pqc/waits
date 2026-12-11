"""Audit every package installed in this Python environment (what the app bundles), torch included.

pip-audit can't look up torch's "+cpu" local builds, so local version suffixes are dropped and each package is
checked as the plain PyPI release with the same version. Exits non-zero if any known vulnerability is found.
    python .github/scripts/audit-env.py
"""
import re
import subprocess
import sys
import tempfile

frozen = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all", "--exclude-editable"],
                        capture_output=True, text=True, check=True).stdout
lines = []
for line in frozen.splitlines():
    line = line.strip()
    if not line or line.startswith("#") or " @ " in line:
        continue
    lines.append(re.sub(r"\+[0-9A-Za-z.]+$", "", line))  # torch==2.15.0+cpu -> torch==2.15.0
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
    f.write("\n".join(lines) + "\n")
print(f"auditing {len(lines)} installed packages", flush=True)
sys.exit(subprocess.run([sys.executable, "-m", "pip_audit", "-r", f.name, "--no-deps", "--disable-pip",
                         "--progress-spinner", "off", "--desc", "on"]).returncode)
