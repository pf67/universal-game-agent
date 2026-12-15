import os
import subprocess
import sys
import time
from pathlib import Path

pid_file = Path("/content/pip_setup.pid")
rc_file = Path("/content/pip_setup.rc")
log_file = Path("/content/pip_setup.log")
runner_file = Path("/content/run_pip_setup.py")


def is_pid_alive(pid: int) -> bool:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return False
    try:
        for line in status_path.read_text(errors="replace").splitlines():
            if line.startswith("State:"):
                return not line.split(":", 1)[1].strip().startswith(("Z", "X"))
    except OSError:
        return False
    return True


if pid_file.is_file():
    try:
        old_pid = int(pid_file.read_text().strip())
    except ValueError:
        old_pid = -1
    if old_pid > 0 and is_pid_alive(old_pid):
        print(f"PIP_SETUP_ALREADY_RUNNING pid={old_pid}")
        if log_file.is_file():
            lines = log_file.read_text(errors="replace").splitlines()
            print("\n".join(lines[-30:]))
        raise SystemExit(0)

if rc_file.is_file() and rc_file.read_text(errors="replace").strip() == "0":
    print("PIP_SETUP_ALREADY_DONE rc=0")
    raise SystemExit(0)

if rc_file.is_file():
    rc_file.unlink()

runner_code = r'''import os
import subprocess
import sys
from pathlib import Path

rc_path = Path("/content/pip_setup.rc")
final_rc = 1
try:
    pkgs = [
        "transformers>=5.26.0,<5.27.0",
        "ms-swift==4.6.2",
        "qwen-vl-utils>=0.0.14",
        "decord",
        "regex",
        "huggingface_hub",
        "av",
        "httpx",
        "json_repair",
        "xgrammar",
        "flash-linear-attention",
    ]
    print("=== PIP PASS 1 (ms-swift==4.6.2) ===", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
    print("=== PIP PASS 2 (datasets>=5.2.0) ===", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "datasets>=5.2.0"], check=True)

    probe_qwen4 = subprocess.run(
        [
            sys.executable,
            "-c",
            "from swift.model.models.qwen import Qwen4MoeLoader; from swift.template.constant import TemplateType; assert getattr(TemplateType, 'qwen4_moe', None) == 'qwen4_moe'",
        ],
        check=False,
    )
    if probe_qwen4.returncode != 0:
        print("=== PIP PASS 3 (ms-swift main --no-deps for Qwen4MoeLoader) ===", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "git+https://github.com/modelscope/ms-swift.git"],
            check=True,
        )

    verify_code = """
import json_repair, xgrammar, torch, transformers, swift, peft, datasets, trl
from datasets.features import Json, List
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration
from swift.model.models.qwen import Qwen4MoeLoader
from swift.template.constant import TemplateType
assert getattr(TemplateType, 'qwen4_moe', None) == 'qwen4_moe'
dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA'
dev_cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
print({
    'torch': torch.__version__,
    'transformers': transformers.__version__,
    'ms_swift': getattr(swift, '__version__', 'installed'),
    'peft': peft.__version__,
    'datasets': datasets.__version__,
    'trl': trl.__version__,
    'gpu': dev_name,
    'compute_capability': dev_cc,
    'qwen4_moe_ready': True,
})
"""
    print("=== VERIFY QWEN4 IMPORTS ===", flush=True)
    subprocess.run([sys.executable, "-c", verify_code], check=True)
    final_rc = 0
finally:
    rc_path.write_text(str(final_rc))
'''

runner_file.write_text(runner_code)
fh = log_file.open("w")
proc = subprocess.Popen(
    [sys.executable, "-u", str(runner_file)],
    stdin=subprocess.DEVNULL,
    stdout=fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    cwd="/content",
)
pid_file.write_text(str(proc.pid))
time.sleep(3)
alive = is_pid_alive(proc.pid)
print(f"LAUNCHED_PIP_SETUP pid={proc.pid} alive={alive}")
if log_file.is_file():
    print(log_file.read_text(errors="replace")[-1500:])
