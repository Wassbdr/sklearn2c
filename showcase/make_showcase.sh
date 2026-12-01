#!/usr/bin/env bash
# Rebuild every showcase artifact from a clean clone (fixed seeds).
#
#   bash showcase/make_showcase.sh           tests, benchmarks, firmware builds, then the media
#   bash showcase/make_showcase.sh --video   media only, from the committed benchmark results
#
# Requirements:
#   python3 >= 3.9 with venv, gcc + binutils (size)
#   arm-none-eabi-gcc + libnewlib-arm-none-eabi   (Cortex-M sizes; apt install gcc-arm-none-eabi libnewlib-arm-none-eabi)
#   qemu-system-arm, make                         (firmware runs, instruction counts)
#   vhs >= 0.10 (charmbracelet) + ttyd + ffmpeg  (terminal recordings, video encoding)
#   the JetBrains Mono font installed             (terminal recordings; the drawn assets use showcase/video/fonts/)
#
# Outputs: benchmarks/results/{parity,compare}.{md,json}, showcase/results/*.txt, showcase/demo.gif,
#          showcase/videos/{demo,explainer}.mp4 and their stills, showcase/poster.png,
#          showcase/media.json, showcase/showcase.json
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
VIDEO_ONLY=0
case "${1:-}" in
  "") ;;
  --video) VIDEO_ONLY=1 ;;
  *) echo "usage: $0 [--video]" >&2; exit 2 ;;
esac

for tool in python3 gcc size make arm-none-eabi-gcc qemu-system-arm vhs ttyd ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done

if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q ".[test,showcase,bench]"

mkdir -p showcase/results showcase/work showcase/videos
rm -rf showcase/work/*

if [ "$VIDEO_ONLY" = 0 ]; then

echo "== tests"
python -m pytest -q -p no:cacheprovider | tee showcase/results/pytest.txt

echo "== parity table"
python benchmarks/parity_table.py

echo "== comparison with m2cgen, emlearn, micromlgen, TL2cgen on Cortex-M0+/M4F/M7 (about 16 min)"
python benchmarks/compare.py
python benchmarks/report.py --summary

echo "== Cortex-M4 firmware builds"
(
  cd showcase/work
  python "$ROOT/examples/train_fault_classifier.py" >/dev/null
  python "$ROOT/examples/train_fault_classifier.py" --model forest >/dev/null
  for m in fault_tree fault_forest; do
    sklearn2c "$m.joblib" -o "$m.c" >/dev/null
    echo "## $m"
    "$ROOT/examples/arm_cortex_m/build.sh" "$m.c" "arm/$m"
  done
) | tee showcase/results/arm_cortex_m4.txt
fi

echo "== hero GIF (vhs, real run)"
vhs showcase/video/hero.tape
ffmpeg -loglevel error -y -i showcase/work/hero.webm \
  -vf "fps=10,scale=1280:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  showcase/demo.gif

echo "== demo video (vhs, real run, then captions and zooms)"
vhs showcase/video/demo.tape
python showcase/video/demo.py

echo "== explainer video (drawn from the results)"
python showcase/video/explainer.py

echo "== stills, poster, showcase.json, media.json"
python showcase/video/stills.py
python showcase/make_poster.py
python showcase/build_json.py
python showcase/video/media.py
echo "done"
