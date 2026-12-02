# Local Document OCR skill

Convert scanned PDFs to Markdown on an Apple Silicon Mac. OvisOCR2 reads one page at a time and keeps the page order and HTML tables. Apple Vision and Tesseract provide separate reference readings and flag discrepancies for review. The skill also works directly from Terminal.

## Set up once

1. Download the release ZIP and extract it to a folder you want to keep. Open Terminal in that folder.
2. Install Apple Silicon [Homebrew](https://brew.sh/) and the Apple Command Line Tools (`xcode-select --install`) if needed.
3. Run `bash setup.sh`. It installs the missing Homebrew tools, sets up a private Python environment in `.runtime`, builds the Apple Vision helper and downloads the pinned OvisOCR2 model (about 0.8 GB). Allow a few GB of disk space for the dependencies and model.

This release requires an Apple Silicon Mac (M-series) with macOS 26 or later. A Mac with 16 GB or more memory is a practical starting point. The runner keeps an 8 GiB reserve, so available memory also matters. Setup needs internet access. The conversion itself runs offline.

## Try it

```sh
./ocr check
./ocr run --source examples/synthetic-scans.pdf --output sample-result
open sample-result/document.md
```

The sample includes invented text and a small table. The command writes `document.md` in the new output folder, along with raw page text, reference readings and a status file. Compare the table against the sample PDF. `examples/expected.json` lists the expected text, rows and review flag.

To convert your own PDF, use its path in place of `examples/synthetic-scans.pdf` and choose a new output name. Use ordinary local folders for input and output. The runner rejects symlinks and any path through a folder named `Private`.

```sh
./ocr run --source "/path/to/scanned document.pdf" --output "/path/to/new result"
./ocr status --output "/path/to/new result"
```

Use `--pages '1,3-5'` for selected PDF pages. Resume an interrupted run with `--resume` and the same source, output and settings. Add `--retry-incomplete` if you want to retry a page that reached a token limit. Page coverage and review flags are listed in `status.json`. Check tables, figures, handwriting and any flagged text against the source.

## Install as a local agent skill

Run setup in the extracted folder before registering the skill. Add the **whole folder**, with `SKILL.md`, `ocr`, `scripts` and `.runtime` together, to your agent's local skill location. For example, from inside the folder in a Codex setup that uses the local skills directory below:

```sh
mkdir -p "$HOME/.agents/skills"
skill_link="$HOME/.agents/skills/local-document-ocr"
if [ ! -e "$skill_link" ] && [ ! -L "$skill_link" ]; then
    ln -s "$(pwd -P)" "$skill_link"
fi
```

If a skill with that name is already installed, leave it in place and use the Terminal command from this folder. Otherwise start a fresh agent session, select `local-document-ocr` and specify the PDF and where to save the result. The agent needs local shell access, write access to the output folder and access to the Mac GPU (Metal). If the agent's sandbox blocks Metal, run the command from Terminal on the Mac.

## Model and release contents

The installer fetches a fixed revision of [OvisOCR2-6bit](https://huggingface.co/mlx-community/OvisOCR2-6bit), Apache 2.0, for Apple Silicon MLX. The repository contains the skill, local runner, setup scripts and a synthetic test PDF. Model weights and the Python environment are installed separately.

For a private handoff, send the **release ZIP** itself, or give the recipient access to the private GitHub repository before sharing its link.
