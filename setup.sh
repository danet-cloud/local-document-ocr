#!/bin/bash
set -euo pipefail
umask 077
export PATH='/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin'
skill_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
runtime="$skill_dir/.runtime"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    printf 'Use native macOS Terminal on an Apple Silicon Mac (M-series).\n' >&2
    exit 2
fi
macos_version="$(sw_vers -productVersion)"
if [[ "${macos_version%%.*}" -lt 26 ]]; then
    printf 'This release requires macOS 26 or later for its pinned MLX build.\n' >&2
    exit 2
fi
if ! command -v brew >/dev/null 2>&1; then
    printf 'Install Apple Silicon Homebrew from https://brew.sh and rerun ./setup.sh.\n' >&2
    exit 2
fi
if ! xcrun --find swiftc >/dev/null 2>&1 || ! xcrun --show-sdk-path >/dev/null 2>&1; then
    printf 'Run xcode-select --install and rerun ./setup.sh after the tools are installed.\n' >&2
    exit 2
fi

for formula in python@3.11 poppler tesseract; do
    if [[ -z "$(brew list --versions "$formula")" ]]; then
        brew install "$formula"
    fi
done
mkdir -p "$runtime/bin" "$runtime/swift-modules"
python_bin="$(brew --prefix python@3.11)/bin/python3.11"
if [[ ! -x "$runtime/venv/bin/python3" ]]; then
    "$python_bin" -m venv "$runtime/venv"
fi
# Python 3.11's bundled pip cannot evaluate some dependency markers in this stack.
"$runtime/venv/bin/python3" -I -m pip --isolated install --no-cache-dir 'pip==26.2.1'
"$runtime/venv/bin/python3" -I -m pip --isolated install --no-cache-dir -r "$skill_dir/requirements.txt"
"$runtime/venv/bin/python3" -I -m pip --isolated check

printf '\nDownloading the pinned OvisOCR2 model to the skill folder.\n'
vision_name="$(HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=0 \
    "$runtime/venv/bin/python3" -I -B - "$skill_dir/scripts/ocr_document.py" <<'PY'
import os
import runpy
import sys

settings = runpy.run_path(sys.argv[1])
os.environ['HF_HOME'] = str(settings['HF_HOME'])
from huggingface_hub import snapshot_download

snapshot_download(settings['MODEL'], revision=settings['MODEL_REVISION'], token=False,
                  cache_dir=settings['HF_HOME'] / 'hub')
settings['cached_snapshot']()
print('vision-ocr-' + settings['digest'](settings['VISION_SOURCE'])[:12])
PY
)"
xcrun swiftc -O -module-cache-path "$runtime/swift-modules" \
    "$skill_dir/scripts/vision_ocr.swift" -o "$runtime/bin/$vision_name"
"$skill_dir/ocr" check
printf '\nLocal Document OCR is ready. See README.md for a sample run and agent installation.\n'
