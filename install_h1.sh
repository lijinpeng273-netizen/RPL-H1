#!/usr/bin/env bash
# Install the standalone H1 trainer.
set -euo pipefail

die() { echo "[H1] $*" >&2; exit 1; }

check_only=0
backend=${TORCH_BACKEND:-cu128}
for arg in "$@"; do
    case "$arg" in
        --cpu) backend=cpu ;;
        --check) check_only=1 ;;
        -h|--help)
            cat <<'EOF'
用法  bash install_h1.sh [--cpu] [--check]
  默认安装 CUDA 版 PyTorch 并验证单卡训练。
  --cpu    安装并验证 CPU 版，默认使用独立环境 rpl-h1-cpu
  --check  只验证已有环境，跳过创建和安装
可设置 CONDA_ROOT、ENV_NAME（默认 rpl-h1）、TORCH_BACKEND（默认 cu128）
以及 TORCH_INDEX_URL（默认使用对应的 PyTorch 官方源）。
EOF
            exit 0 ;;
        *) die "未知参数 $arg，请运行 bash install_h1.sh --help" ;;
    esac
done
case "$backend" in
    cpu) device=cpu; env_name=${ENV_NAME:-rpl-h1-cpu} ;;
    cu126|cu128|cu129) device=cuda; env_name=${ENV_NAME:-rpl-h1} ;;
    *) die "PyTorch 2.8.0 的 TORCH_BACKEND 可选 cu126、cu128、cu129 或 cpu。" ;;
esac
[[ "$env_name" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ && "$env_name" != base ]] || die "请指定独立的 Conda 环境名。"

cd "$(dirname "${BASH_SOURCE[0]}")"
for file in requirements-h1.txt rpl_training/h1/train.py rpl_training/training_runs/{run_expert,run_h1}.sh \
    rpl_training/data/robots/h1/mjcf/{h1,h1_position,h1_training}.xml \
    rpl_training/data/robots/h1/urdf/h1.urdf; do
    [[ -s "$file" ]] || die "缺少 $file，请将完整仓库同步到 $PWD。"
done
compgen -G 'rpl_training/data/robots/h1/meshes/*.STL' >/dev/null || die "缺少 H1 的 STL 网格文件。"
compgen -G 'rpl_training/tests/test_h1_*.py' >/dev/null || die "缺少 H1 测试文件。"

export PYTHONNOUSERSITE=1 PIP_USER=0 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH
if [[ -z ${CONDA_ROOT:-} ]]; then
    if command -v conda >/dev/null; then
        CONDA_ROOT=$(conda info --base)
    else
        for dir in "$HOME"/{miniconda3,anaconda3,miniforge3} /opt/conda; do
            if [[ -x "$dir/bin/conda" ]]; then CONDA_ROOT=$dir; break; fi
        done
    fi
fi
[[ -x "${CONDA_ROOT:-}/bin/conda" ]] || die "找不到 Conda，请安装 Miniconda 或设置 CONDA_ROOT。"
prefix="$CONDA_ROOT/envs/$env_name"
python="$prefix/bin/python"
if [[ ! -d "$prefix/conda-meta" ]]; then
    (( ! check_only )) || die "环境 $prefix 尚未创建。"
    [[ ! -e "$prefix" ]] || die "$prefix 已存在且不是 Conda 环境，请换用其他 ENV_NAME。"
    "$CONDA_ROOT/bin/conda" create -y -p "$prefix" --override-channels -c conda-forge python=3.11 pip
fi
if [[ ! -x "$python" ]] || ! "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    die "$prefix 需要 Python 3.11，请检查已有环境或换用其他 ENV_NAME。"
fi

if (( ! check_only )); then
    echo "[H1] 安装 PyTorch 2.8.0+$backend 到 $prefix"
    "$python" -m pip install --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/$backend}" \
        "torch==2.8.0+$backend"
    "$python" -m pip install -r requirements-h1.txt 'numpy==2.4.6'
fi

export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset WORLD_SIZE RANK LOCAL_RANK
"$python" -m pip check
"$python" - "$device" <<'PY'
import sys

import mujoco
import numpy
import torch

print(f"Python {sys.version.split()[0]} | NumPy {numpy.__version__} | MuJoCo {mujoco.__version__} | PyTorch {torch.__version__}")
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available():
        sys.exit("CUDA 不可用，请检查 NVIDIA 驱动、CUDA_VISIBLE_DEVICES 和 PyTorch 版本。仅使用 CPU 可加 --cpu。")
    print(f"CUDA {torch.version.cuda} | {torch.cuda.device_count()} GPU | {torch.cuda.get_device_name(0)}")
PY
"$python" -m unittest discover -s rpl_training/tests -p 'test_h1_*.py'

echo "[H1] 用 $device 进行一轮小网络训练自检"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
PYTHON="$python" EXPERT=stones NGPUS=1 bash rpl_training/training_runs/run_expert.sh \
    --device "$device" --tiny --envs 2 --steps 6 --epochs 1 --batches 1 --iterations 1 --output "$tmp"
[[ -s "$tmp/stones.pt" ]] || die "训练自检未生成检查点。"

echo "[H1] 验证通过。训练前在当前终端执行"
printf 'cd %q\nsource %q\nconda activate %q\n' "$PWD" "$CONDA_ROOT/etc/profile.d/conda.sh" "$prefix"
