"""Light behavior LoRA with mlx-lm on a 16 GB Apple Silicon Mac.

Trains Qwen2.5-3B-Instruct 4-bit with prompt masking (--mask-prompt) and
gradient checkpointing so peak unified memory stays comfortably within 16 GB.
Policy text stays in docs/ and is not baked into the weights.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
MLX_PYTHON = Path.home() / "mlx-env" / "bin" / "python"
DATA = Path(__file__).resolve().parent / "data"
ADAPTER = ROOT / "adapters" / "placement-behavior"


def main() -> None:
    if not MLX_PYTHON.exists():
        sys.exit(f"mlx-lm environment not found at {MLX_PYTHON}")
    data_python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    subprocess.check_call([data_python, str(Path(__file__).with_name("build_dataset.py"))], cwd=ROOT)
    ADAPTER.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(MLX_PYTHON),
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "--train",
        "--data",
        str(DATA),
        "--mask-prompt",
        "--fine-tune-type",
        "lora",
        "--batch-size",
        "1",
        "--num-layers",
        "4",
        "--max-seq-length",
        "2560",
        "--iters",
        "120",
        "--learning-rate",
        "1e-5",
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        "40",
        "--val-batches",
        "4",
        "--save-every",
        "60",
        "--grad-checkpoint",
        "--seed",
        "7",
        "--adapter-path",
        str(ADAPTER),
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


if __name__ == "__main__":
    main()
