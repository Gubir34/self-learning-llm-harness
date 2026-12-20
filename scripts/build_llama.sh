#!/usr/bin/env bash
# llama.cpp'yi bu makinenin GPU'suna uygun backend ile derler.
#   ./scripts/build_llama.sh                 # otomatik algıla
#   ./scripts/build_llama.sh cuda|rocm|vulkan|metal|cpu [hedef_klasör]
set -euo pipefail
BACKEND="${1:-auto}"
DIR="${2:-$HOME/llama.cpp}"

if [ "$BACKEND" = auto ]; then
  if [ "$(uname)" = Darwin ]; then BACKEND=metal
  elif command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then BACKEND=cuda
  elif [ -d /opt/rocm ] || command -v hipcc >/dev/null; then BACKEND=rocm
  elif command -v glslc >/dev/null || [ -n "${VULKAN_SDK:-}" ]; then BACKEND=vulkan
  else BACKEND=cpu; fi
fi
echo ">> backend: $BACKEND  klasör: $DIR"

[ -d "$DIR" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$DIR"
cd "$DIR"
FLAGS=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=ON)
case "$BACKEND" in
  cuda)
    [ -d /opt/cuda/bin ] && export PATH=/opt/cuda/bin:$PATH
    [ -d /usr/local/cuda/bin ] && export PATH=/usr/local/cuda/bin:$PATH
    # Sadece bu makinedeki kartın mimarisi (ör. 4060 = 89): derleme çok daha hızlı.
    # Başka kartlara da dağıtacaksan: CUDA_ARCH="75;86;89;120" ./scripts/build_llama.sh cuda
    ARCH="${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}"
    FLAGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${ARCH:-native}") ;;
  rocm)
    GFX="${AMDGPU_TARGETS:-$(rocminfo 2>/dev/null | grep -o 'gfx[0-9a-f]*' | grep -v gfx000 | head -1)}"
    FLAGS+=(-DGGML_HIP=ON -DAMDGPU_TARGETS="$GFX")
    export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" ;;
  vulkan) FLAGS+=(-DGGML_VULKAN=ON) ;;     # AMD, Intel Arc, NVIDIA; Windows/Linux
  metal)  FLAGS+=(-DGGML_METAL=ON) ;;      # Apple Silicon (macOS'ta varsayılan)
  cpu)    FLAGS+=(-DGGML_BLAS=OFF) ;;
  *) echo "bilinmeyen backend: $BACKEND"; exit 1 ;;
esac
GEN=(); command -v ninja >/dev/null && GEN=(-G Ninja)
cmake -B build "${GEN[@]}" "${FLAGS[@]}"
cmake --build build -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" --target llama-server llama-quantize
echo "$BACKEND" > build/HARNESS_BACKEND
echo
echo "Tamam: $DIR/build/bin/llama-server"
echo "config.toml -> [paths].llama_server = \"$DIR/build/bin/llama-server\""
[ "$BACKEND" != cuda ] && [ "$BACKEND" != metal ] && echo "Not: algılama farklı çıkarsa HARNESS_BACKEND=$BACKEND ile başlat."
