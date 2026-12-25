#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: start this pod with an NVIDIA GPU" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y build-essential cmake ninja-build
  fi
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found. Use a Runpod CUDA image (e.g. runpod/pytorch with CUDA 12.x) or install the CUDA toolkit." >&2
  echo "Then rerun this script." >&2
  exit 1
fi
nvcc --version | tail -2

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBIOBRAIN_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBIOBRAIN_BUILD_TESTS=ON
cmake --build build -j "$(nproc)"
ctest --test-dir build --output-on-failure

echo
echo "Build complete. Verify the A40 memory plan:"
./build/biobrain --memory-map --neurons 1000000 --grid 256
echo
echo "Human-scale tiered plan (100B neurons, 80 GB class):"
./build/biobrain --human --memory-map

cat <<'EOF'

Human-scale tiered 100B run on the GPU (this build includes the tiered CUDA kernels):
  ./build/biobrain --human --cuda --duration 10 --report report_human.json
  ./build/biobrain --human --cuda --vram-gb 48 --memory-map
Without --cuda the tiered kernels run through the sequential CPU emulator.

Embodied 2026 life (v1) and employee/owner work shift (v2) on this build:
  ./scripts/run_life_2026.sh 3            # 3 simulated 2026 days on curated real data
  ./scripts/run_work_2026.sh              # owner, bookshop, 9h awake shift x 2 days
  ./build/biobrain --mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --work employee --tasks tasks.jsonl --output results.jsonl
  python scripts/fetch_feed.py            # refresh curated real-world feed + weather
  python scripts/fetch_eyes.py 64 60      # refresh real photographs for the eyes (data/eyes)
  ./build/biobrain --see data/eyes/eye_003_flower.ppm   # run the eyes -> V1 -> IT pipeline on a real photo
  ./scripts/run_studio_2026.sh 3 1 owner  # studio business: code/science/design/web/data work via the computer-use agent
  ./build/biobrain --skill "write python code for primes below 200" --pc skills_out --feed data/feed
  ./build/biobrain --skill "design a responsive website for mountain coffee roasters" --pc skills_out --feed data/feed
  ./build/biobrain --computer-use --pc cu_out --pc-desktop --computer-actions "capture" --report cu.json
  ./build/biobrain --mind "What is photosynthesis?" --feed data/feed
  ./build/biobrain --values "curiosity=0.9,health=0.6,social=0.4,calm=0.4,achievement=0.7" --mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --life-years 85 --life-focus-every 30 --report life_report.json
  ./build/biobrain --memory soul --feed data/feed --say "Hello, how do you feel?" --voice reply.wav
  ./build/biobrain --memory soul --feed data/feed --chat
  ./build/biobrain --gpu rtx6000pro --memory-map
  ./build/biobrain --room 7 --room-dir room --feed data/feed --report room_report.json
  ./build/biobrain --discover pendulum --quiet
  ./build/biobrain --invent "solar energy storage" --feed data/feed --quiet
  ./build/biobrain --gpu rtx6000pro --learn-years 1000000 --learn-within-hours 3 --human --cuda --duration 10800 --report fast_learning.json
  ./build/biobrain --learn-max --mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --life-years 12 --life-focus-every 365 --report fast_life.json
  ./build/biobrain --room 10 --room-dir room --feed data/feed --report room.json   # includes the awareness indicator battery
See docs/life_work_2026.md, docs/computer_use.md, docs/mind.md, docs/soul.md, docs/create.md, docs/fast_learning.md and docs/awareness.md.
Type-check the CUDA-only sources without a toolkit via scripts/check_cuda_syntax.sh.

Next steps on the A40 pod:
  ./build/biobrain --neurons 1000000 --grid 256 --cuda --speed max --scenario stage1 --report report_stage1.json
  ./build/biobrain --neurons 1000000 --grid 256 --cuda --viewer --port 8080 --scenario free
For the viewer on a remote pod, forward port 8080 from your laptop:
  ssh -L 8080:localhost:8080 <pod-ssh-host> -p <pod-ssh-port> -i <key>
then open http://localhost:8080/
For a 16K-neuron interactive CPU prototype:
  ./build/biobrain --neurons 16000 --grid 24 --syn-per-neuron 20 --viewer --port 8080 --scenario free
EOF
