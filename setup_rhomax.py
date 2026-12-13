"""Prepare an isolated RhoMax 2 installation on an internet-connected computer."""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".rhomax"
VENV = ROOT / ".venv"
WINDOWS = os.name == "nt"
PYTHON = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
MMSEQS_VERSION = "20-ae60e"
MMSEQS_ASSETS = {
    ("Linux", "x86_64"): ("mmseqs-linux-sse41.tar.gz", "f6ab59defde7d65ea7d55dd33aed167ada87cdae8b6b85fd4ba2dc6f00aa7775"),
    ("Linux", "aarch64"): ("mmseqs-linux-arm64.tar.gz", "8bb0cb62c6583eb196a17b0b894d80b57489f48d700a258911420f8b7ad42727"),
    ("Darwin", "x86_64"): ("mmseqs-osx-universal.tar.gz", "9a7f8f52e97c53eccd33745328f864482ac06425f97dfe0584a07e123ee77f95"),
    ("Darwin", "aarch64"): ("mmseqs-osx-universal.tar.gz", "9a7f8f52e97c53eccd33745328f864482ac06425f97dfe0584a07e123ee77f95"),
    ("Windows", "x86_64"): ("mmseqs-win64.zip", "56d79e866cbd0080f17fb51693c750f210ee315f96774b6c1b2eb89924b52540"),
}


def run(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True, **kwargs)


def torch_index(device):
    if device == "cpu" or not shutil.which("nvidia-smi"):
        return None if platform.system() == "Darwin" else "https://download.pytorch.org/whl/cpu"
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi.stdout)
    version = tuple(map(int, match.groups())) if smi.returncode == 0 and match else (0, 0)
    if version >= (12, 8):
        return "https://download.pytorch.org/whl/cu128"
    if version >= (12, 6):
        return "https://download.pytorch.org/whl/cu126"
    if version >= (11, 8):
        return "https://download.pytorch.org/whl/cu118"
    return "https://download.pytorch.org/whl/cpu"


def install_mmseqs():
    system = platform.system()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    if supplied := shutil.which("mmseqs"):
        run([supplied, "version"])
        return Path(supplied).resolve()
    asset = MMSEQS_ASSETS.get((system, machine))
    if not asset:
        raise ValueError(f"No bundled MMseqs2 release for {system} {machine}. Install mmseqs on PATH, then retry.")
    name, expected = asset
    location = STATE / f"mmseqs-{MMSEQS_VERSION}"
    command = "mmseqs.exe" if WINDOWS else "mmseqs"
    if not location.exists():
        STATE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=STATE) as temp:
            scratch = Path(temp)
            archive = scratch / name
            url = f"https://github.com/soedinglab/MMseqs2/releases/download/{MMSEQS_VERSION}/{name}"
            print(f"Downloading {name} from the official MMseqs2 release", flush=True)
            checksum = hashlib.sha256()
            with urlopen(url, timeout=90) as response, archive.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    checksum.update(block)
                    stream.write(block)
            if checksum.hexdigest() != expected:
                raise ValueError(f"MMseqs2 checksum mismatch for {name}")
            extracted = scratch / "extracted"
            if name.endswith(".zip"):
                with zipfile.ZipFile(archive) as package:
                    package.extractall(extracted)
            else:
                with tarfile.open(archive) as package:
                    if hasattr(tarfile, "data_filter"):
                        package.extractall(extracted, filter="data")
                    else:
                        # The full archive is verified against the pinned release checksum.
                        package.extractall(extracted)
            extracted.rename(location)
    candidates = sorted(path for path in location.rglob(command) if path.is_file())
    if not candidates:
        raise ValueError(f"MMseqs2 executable missing in {location}")
    binary = candidates[0].resolve()
    if WINDOWS:
        # The Windows release uses BusyBox for MMseqs2's shell workflows.
        # Install its applets as hardlinks so setup does not invoke the UAC wrapper.
        if not binary.with_name("bash").exists() and not binary.with_name("bash.exe").exists():
            run([binary.with_name("busybox.exe"), "--install", binary.parent])
    run([binary, "version"])
    return binary


CONFIGURE = r"""
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

state, binary, requested = sys.argv[1:]
state = Path(state)
device = "cpu"
if requested != "cpu" and torch.cuda.is_available():
    try:
        torch.empty(1, device="cuda").fill_(0)
        torch.cuda.synchronize()
    except RuntimeError as error:
        if requested == "cuda":
            raise
        print(f"CUDA check failed. Using CPU: {error}", flush=True)
    else:
        device = "cuda"
if requested == "cuda" and device != "cuda":
    sys.exit("PyTorch could not use CUDA. Check the NVIDIA driver or rerun with --device cpu.")
training = yaml.safe_load(Path("configs/training.yaml").read_text(encoding="utf-8"))
preprocessing = yaml.safe_load(Path("configs/preprocessing.yaml").read_text(encoding="utf-8"))
files = ["config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"]
repo, revision = training["checkpoint"], training["revision"]
try:
    snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
except LocalEntryNotFoundError:
    snapshot = None
if snapshot is None or not all((snapshot / name).is_file() for name in files):
    print(f"Downloading {repo} ({revision}); the weights are about 2.6 GB", flush=True)
    snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=files))
if not all((snapshot / name).is_file() for name in files):
    sys.exit("The pinned ESM-2 snapshot is incomplete. Rerun setup with internet access.")

training.update(device=device, local_files_only=True)
if binary:
    preprocessing["grouping"].update(method="mmseqs", executable=binary)
(state / "training.yaml").write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")
(state / "preprocessing.yaml").write_text(yaml.safe_dump(preprocessing, sort_keys=False), encoding="utf-8")
print(f"Setup ready: {repo} is cached; training device = {device}", flush=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-mmseqs", action="store_true", help="Use the default edit grouping (up to 500 unique sequences)")
    parser.add_argument("--dry-run", action="store_true", help="Show the setup plan without downloading or writing anything")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("RhoMax 2 requires Python 3.10 or newer")
    try:
        index = torch_index(args.device)
        if args.device == "cuda" and (not index or index.endswith("/cpu")):
            raise ValueError("No compatible NVIDIA driver detected for the CUDA wheels. Try --device cpu.")
        print(f"Local environment: {VENV}. PyTorch source: {index or 'PyPI'}.", flush=True)
        print("Setup includes Python dependencies and the pinned ESM-2 650M weights.", flush=True)
        if not args.skip_mmseqs:
            print("Setup also installs MMseqs2 or reuses it from PATH.", flush=True)
        if args.dry_run:
            return
        if not PYTHON.is_file():
            venv.EnvBuilder(with_pip=True).create(VENV)
        torch = [PYTHON, "-m", "pip", "install"]
        if index:
            torch.extend(["--index-url", index])
            if "/cu1" in index:
                installed = run(
                    [PYTHON, "-c", "from importlib.metadata import packages_distributions; "
                     "from importlib.metadata import version; "
                     "print(version('torch') if 'torch' in packages_distributions() else '')"],
                    capture_output=True, text=True,
                ).stdout.strip()
                if installed.endswith("+cpu"):
                    torch.append("--force-reinstall")
        run([*torch, "torch>=2"])
        run([PYTHON, "-m", "pip", "install", "-e", ".[science]"])
        binary = "" if args.skip_mmseqs else str(install_mmseqs())
        STATE.mkdir(parents=True, exist_ok=True)
        run([PYTHON, "-c", CONFIGURE, STATE, binary, args.device])
        python = "." + os.sep + str(PYTHON.relative_to(ROOT))
        format_command = subprocess.list2cmdline if WINDOWS else shlex.join
        print("\nRun from the repo folder, replacing measurements.csv with your CSV:")
        print(format_command([python, "scripts/preprocess_all.py", "--input", "measurements.csv",
                              "--config", ".rhomax/preprocessing.yaml", "--output", "data/training_ready/v1"]))
        print(format_command([python, "scripts/train.py", "--data", "data/training_ready/v1",
                              "--config", ".rhomax/training.yaml", "--reports", "outputs/reports"]))
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Setup step exited with code {error.returncode}. See the output above, then rerun setup.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Setup stopped: {error}\nRerun after fixing the problem to reuse completed downloads.\n")


if __name__ == "__main__":
    main()
