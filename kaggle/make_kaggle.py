"""Package GulfBench for Kaggle.

Builds two folders under kaggle/build/:
  code/    the project (src, data, pyproject) as a private Kaggle dataset
  kernel/  a GPU notebook that installs the project and runs every model

Usage:
  python kaggle/make_kaggle.py --user YOUR_KAGGLE_USERNAME
  kaggle datasets create -p kaggle/build/code -r zip      # first time
  kaggle datasets version -p kaggle/build/code -r zip -m "update"   # later
  kaggle kernels push -p kaggle/build/gulfbench-run --accelerator NvidiaTeslaT4   # 2x T4 GPU
  kaggle kernels status YOUR_KAGGLE_USERNAME/gulfbench-run
  kaggle kernels output YOUR_KAGGLE_USERNAME/gulfbench-run -p results
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle" / "build"
CODE_SLUG = "gulfbench-code"
KERNEL_SLUG = "gulfbench-run"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


NOTEBOOK_CELLS = [
    md(
        "# GulfBench run on Kaggle\n\n"
        "Installs GulfBench from the attached `gulfbench-code` dataset and scores every model.\n"
        "Results go to `/kaggle/working/results` (the notebook's Output tab).\n\n"
        "Gated models (Llama, Gemma) need a Hugging Face token: Add-ons → Secrets → `HF_TOKEN`, "
        "and the licence accepted on huggingface.co. Without it they are skipped."
    ),
    code(
        "import glob, os, shutil, subprocess\n"
        "src = os.path.dirname(glob.glob('/kaggle/input/**/pyproject.toml', recursive=True)[0])\n"
        "shutil.copytree(src, '/kaggle/working/gulfbench', dirs_exist_ok=True)\n"
        "os.chdir('/kaggle/working/gulfbench')\n"
        "# Kaggle may keep uploaded folders as zips; unpack any that are still zipped.\n"
        "import zipfile\n"
        "for z in glob.glob('*.zip'):\n"
        "    if not os.path.isdir(z[:-4]):\n"
        "        zipfile.ZipFile(z).extractall(z[:-4])\n"
        "print(sorted(os.listdir('.')))\n"
        "subprocess.run(['pip', 'install', '-q', '-e', '.[models,report]', 'bitsandbytes'], check=True)\n"
        "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])"
    ),
    code(
        "try:\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')\n"
        "    print('HF_TOKEN loaded')\n"
        "except Exception:\n"
        "    print('No HF_TOKEN secret: gated models (Llama, Gemma) will be skipped.')"
    ),
    code(
        "import sys, time\n"
        "sys.path.insert(0, 'src')\n"
        "from gulfbench.models import DEFAULT_MODELS\n"
        "\n"
        "# Downloads go to /tmp and are deleted after each model, so disk never fills up.\n"
        "os.environ['HF_HOME'] = '/tmp/hf'\n"
        "SMALL = ('0.5B', '1.5B')\n"
        "status = {}\n"
        "MODELS = __MODELS__\n"
        "for model in MODELS:\n"
        "    big = model != 'random' and not any(s in model for s in SMALL)\n"
        "    cmd = ['gulfbench', 'run', '--model', model, '--out', '/kaggle/working/results'] + (['--4bit'] if big else [])\n"
        "    print('\\n$', ' '.join(cmd), flush=True)\n"
        "    t = time.time()\n"
        "    ok = subprocess.run(cmd).returncode == 0\n"
        "    status[model] = f\"{'ok' if ok else 'FAILED'} ({time.time() - t:.0f}s)\"\n"
        "    shutil.rmtree('/tmp/hf', ignore_errors=True)\n"
        "print()\n"
        "for m, s in status.items():\n"
        "    print(f'{s:16s} {m}')"
    ),
    code(
        "subprocess.run(['gulfbench', 'report', '--results', '/kaggle/working/results', '--out', '/kaggle/working/results'])\n"
        "print(open('/kaggle/working/results/leaderboard.md', encoding='utf-8').read())\n"
        "shutil.rmtree('/kaggle/working/gulfbench', ignore_errors=True)  # keep the Output tab to results only"
    ),
]


def build(user: str, slug: str = KERNEL_SLUG, models: list[str] | None = None) -> None:
    models = models or None
    shutil.rmtree(BUILD / "code", ignore_errors=True)
    shutil.rmtree(BUILD / slug, ignore_errors=True)

    code_dir = BUILD / "code"
    code_dir.mkdir(parents=True)
    for name in ("src", "data"):
        shutil.copytree(ROOT / name, code_dir / name, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(ROOT / name, code_dir / name)
    (code_dir / "dataset-metadata.json").write_text(
        json.dumps({"title": "GulfBench code", "id": f"{user}/{CODE_SLUG}", "licenses": [{"name": "CC-BY-4.0"}]}, indent=1),
        encoding="utf-8",
    )

    kernel_dir = BUILD / slug
    kernel_dir.mkdir(parents=True)
    notebook = {
        "cells": [dict(c, source=c["source"].replace("__MODELS__", repr(models) if models else "['random'] + DEFAULT_MODELS")) for c in NOTEBOOK_CELLS],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (kernel_dir / f"{slug}.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{slug}",
                "title": slug.replace("-", " ").title(),
                "code_file": f"{slug}.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{CODE_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"Built {BUILD}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="your Kaggle username")
    parser.add_argument("--slug", default=KERNEL_SLUG, help="notebook name on Kaggle")
    parser.add_argument("--models", nargs="*", help="only these models (default: all)")
    a = parser.parse_args()
    build(a.user, a.slug, a.models)
