#!/usr/bin/env bash
# Set up a fresh Google Colab GPU runtime (Ubuntu, root, CUDA toolkit present) for `photo2avatar build`.
# Usage: bash scripts/setup_colab.sh [repo-url-or-local-path]
# Safe to run again: finished steps are skipped.
set -euo pipefail

REPO="${1:-https://github.com/cigdem-gokdas/photo2avatar}"
BLENDER_VERSION="${BLENDER_VERSION:-4.5.18}"
BLENDER_SERIES="${BLENDER_VERSION%.*}"
NODE_VERSION="${NODE_VERSION:-20.18.1}"
NODE_MIN=20

step() { printf '\n==> %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

export PATH="$HOME/.local/bin:$PATH"
SUDO=""
if [ "$(id -u)" -ne 0 ] && have sudo; then SUDO="sudo"; fi

# ---------------------------------------------------------------- 1. uv
step "1/7 uv"
if have uv; then
  echo "uv already installed: $(uv --version)"
else
  curl -LsSf https://astral.sh/uv/install.sh | sh
  echo "installed $(uv --version)"
fi

# ---------------------------------------------------------------- 2. system libraries
step "2/7 System libraries (Blender, MediaPipe, ffmpeg)"
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
  curl ca-certificates git unzip xz-utils ffmpeg \
  libgles2 libegl1 libgl1 libsm6 libice6 libxi6 libxkbcommon0 libxrender1 libxxf86vm1 libxfixes3 \
  >/dev/null
echo "done"

# ---------------------------------------------------------------- 3. repository + python env
step "3/7 Repository and Python environment"
if [ -f pyproject.toml ] && grep -q '^name = "photo2avatar"' pyproject.toml; then
  REPO_DIR="$PWD"
  echo "using the current directory: $REPO_DIR"
elif [ -d "$REPO" ] && [ -f "$REPO/pyproject.toml" ]; then
  REPO_DIR="$(cd "$REPO" && pwd)"
  echo "using local repo: $REPO_DIR"
else
  REPO_DIR="$PWD/photo2avatar"
  if [ -d "$REPO_DIR/.git" ]; then
    echo "already cloned: $REPO_DIR"
  else
    git clone --depth 1 "$REPO" "$REPO_DIR"
  fi
fi
cd "$REPO_DIR"

# nvcc is needed to compile the `diso` CUDA extension
if ! have nvcc; then
  for d in /usr/local/cuda /usr/local/cuda-*; do
    if [ -x "$d/bin/nvcc" ]; then export CUDA_HOME="$d"; export PATH="$d/bin:$PATH"; break; fi
  done
fi
have nvcc || { echo "nvcc not found: this runtime needs the CUDA toolkit" >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
echo "nvcc: $(nvcc --version | tail -n 1)"
# T4 is compute capability 7.5; avoids compiling for every architecture
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}"

uv sync --extra triposg

# ---------------------------------------------------------------- 4. Blender
step "4/7 Blender $BLENDER_VERSION"
if have blender && blender -b --factory-startup --version 2>/dev/null | grep -q "Blender $BLENDER_SERIES"; then
  echo "already installed: $(command -v blender)"
else
  DIR="/opt/blender-$BLENDER_VERSION-linux-x64"
  if [ ! -x "$DIR/blender" ]; then
    URL="https://download.blender.org/release/Blender$BLENDER_SERIES/blender-$BLENDER_VERSION-linux-x64.tar.xz"
    echo "downloading $URL"
    $SUDO mkdir -p /opt
    curl -fL "$URL" | $SUDO tar -xJ -C /opt
  fi
  $SUDO ln -sf "$DIR/blender" /usr/local/bin/blender
  echo "linked /usr/local/bin/blender -> $DIR/blender"
fi
blender -b --factory-startup --version | head -n 1

# ---------------------------------------------------------------- 5. MPFB extension
step "5/7 MPFB extension"
# user data lives in <blender user dir>/extensions/.user/<repo>/mpfb/data (see doctor.py)
BL_USER="${BLENDER_USER_RESOURCES:-${XDG_CONFIG_HOME:-$HOME/.config}/blender/$BLENDER_SERIES}"
EXT="$BL_USER/extensions"
find_mpfb() { find "$EXT" -mindepth 3 -maxdepth 3 -path '*/mpfb/__init__.py' 2>/dev/null | head -n 1; }
if [ -n "$(find_mpfb)" ]; then
  echo "already installed"
else
  blender -b --online-mode --command extension install --enable mpfb
fi
MPFB_INIT="$(find_mpfb)"
[ -n "$MPFB_INIT" ] || { echo "MPFB extension not found under $EXT" >&2; exit 1; }
MPFB_REPO="$(basename "$(dirname "$(dirname "$MPFB_INIT")")")"
echo "extension repo: $MPFB_REPO"

# ---------------------------------------------------------------- 6. MPFB asset packs (CC0)
step "6/7 MPFB asset packs"
DATA="$EXT/.user/$MPFB_REPO/mpfb/data"
mkdir -p "$DATA"
declare -A PACK_URL=(
  [makehuman_system_assets]="https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
  [faceunits01]="https://files.makehumancommunity.org/functional/faceunits01.zip"
  [visemes02]="https://files.makehumancommunity.org/functional/visemes02.zip"
)
for pack in makehuman_system_assets faceunits01 visemes02; do
  if [ -f "$DATA/packs/$pack.json" ]; then
    echo "$pack: already installed"
    continue
  fi
  echo "$pack: downloading"
  zip="$(mktemp --suffix=.zip)"
  curl -fL -o "$zip" "${PACK_URL[$pack]}"
  unzip -q -o "$zip" -d "$DATA"
  rm -f "$zip"
  [ -f "$DATA/packs/$pack.json" ] || { echo "$pack: packs/$pack.json missing after unzip into $DATA" >&2; exit 1; }
  echo "$pack: installed"
done

# ---------------------------------------------------------------- 7. Node.js
step "7/7 Node.js $NODE_MIN+"
node_major() { node --version 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/'; }
if have node && [ "$(node_major)" -ge "$NODE_MIN" ] 2>/dev/null; then
  echo "already installed: $(node --version)"
else
  NODE_DIR="/opt/node-v$NODE_VERSION-linux-x64"
  if [ ! -x "$NODE_DIR/bin/node" ]; then
    curl -fL "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.xz" | $SUDO tar -xJ -C /opt
  fi
  for b in node npm npx; do $SUDO ln -sf "$NODE_DIR/bin/$b" "/usr/local/bin/$b"; done
  hash -r
  echo "installed $(node --version)"
fi

# ---------------------------------------------------------------- doctor
step "photo2avatar doctor"
uv run photo2avatar doctor
echo
echo "Setup finished. Repo: $REPO_DIR"
