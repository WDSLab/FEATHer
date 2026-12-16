#!/bin/bash
# ============================================================================
# Clone baseline upstream repositories.
#
# Each baseline lives at baselines/<Name>/<Name>-main/ (gitignored). The
# matching wrapper.py adapts the upstream Model(configs) interface to our
# unified Model(seq_len, pred_len, d_model, ...) call.
#
# Idempotent: skips any baseline already cloned.
#
# Usage:
#     bash setup_baselines.sh           # clone all
#     bash setup_baselines.sh FITS      # clone one
# ============================================================================

set -e

cd "$(dirname "$0")/baselines"

declare -A REPOS=(
  ["FITS/FITS-main"]="https://github.com/VEWOXIC/FITS.git"
  ["SparseTSF/SparseTSF-main"]="https://github.com/lss-1138/SparseTSF.git"
  ["DLinear/DLinear-main"]="https://github.com/cure-lab/LTSF-Linear.git"
  ["DiPE_Linear/DiPE_Linear-main"]="https://github.com/wintertee/DiPE-Linear.git"
  ["MDMLP_EIA/MDMLP_EIA-main"]="https://github.com/zh1985csuccsu/MDMLP-EIA.git"
  ["TimeMixer/TimeMixer-main"]="https://github.com/kwuking/TimeMixer.git"
  ["PatchTST/PatchTST-main"]="https://github.com/yuqinie98/PatchTST.git"
  ["iTransformer/iTransformer-main"]="https://github.com/thuml/iTransformer.git"
  ["TQNet/TQNet-main"]="https://github.com/ACAT-SCUT/TQNet.git"
)

# Upstream commits used. A fresh clone is checked out at exactly this commit.
declare -A PINS=(
  ["FITS"]="d040bb015b6299da26d879b90dd19c80fb72c160"
  ["SparseTSF"]="b8c2740eecc84d8095ffce49ba5acafe68e53bb8"
  ["DLinear"]="0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6"
  ["DiPE_Linear"]="b26e25015fba2c6a32e1f4eae8d337ccd9fe4067"
  ["MDMLP_EIA"]="0d68442c014a4f796d3396a879d1bf08c260c5b5"
  ["TimeMixer"]="e24610583b36fdd8c76cc17a8df4e65759a5f460"
  ["PatchTST"]="204c21efe0b39603ad6e2ca640ef5896646ab1a9"
  ["iTransformer"]="c2426e68ca13f74aaec08045c5c724d8ad328124"
  ["TQNet"]="15e19cb23483ed52398566c4baa959168cfffa57"
)

# Optional positional arg: clone only this baseline
TARGET_NAME="${1:-}"

for target in "${!REPOS[@]}"; do
  name="${target%%/*}"
  if [ -n "$TARGET_NAME" ] && [ "$name" != "$TARGET_NAME" ]; then
    continue
  fi

  # Make sure parent dir exists
  mkdir -p "$(dirname "$target")"

  if [ -d "$target" ]; then
    echo "[skip ] $target already present"
  else
    url="${REPOS[$target]}"
    echo "[clone] $url"
    echo "        -> $target"
    git clone "$url" "$target"
    pin="${PINS[$name]:-}"
    if [ -n "$pin" ]; then
      git -C "$target" checkout --quiet "$pin" && echo "        pinned at ${pin:0:7}"
    fi
  fi
done

echo ""
echo "All requested baselines are present under baselines/."
