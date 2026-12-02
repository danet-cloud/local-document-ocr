#!/usr/bin/env python3
"""Local, resumable page OCR. stdout contains operational metadata only.

The launcher is standard-library Python. The private worker uses the already
installed Ovis MLX environment. All generated artefacts stay in --output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
from html import unescape
from html.parser import HTMLParser
import importlib.util
import json
import math
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import sys
import threading
import time

VERSION = 1
HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
SCRIPT = Path(__file__).resolve()
RUNTIME = SCRIPT.parent.parent / '.runtime'
PYTHON = RUNTIME / 'venv/bin/python3'
HF_HOME = RUNTIME / 'hf-cache'
MODEL = 'mlx-community/OvisOCR2-6bit'
MODEL_REVISION = '17f8257d8ebc1c7994f55fe022222bb9f4ae4a0b'
VISION_SOURCE = SCRIPT.with_name('vision_ocr.swift')
VISION_CACHE = RUNTIME / 'bin'
PROMPT = '''Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown.
Preserve the original text without translation or paraphrasing.'''


class OCRFailure(Exception):
    """A safe operational error code, never source content."""


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def has_private_component(path):
    components = path.parts[1:]
    # macOS uses a system directory named /private for /tmp and /var.
    if components[:1] == ('private',):
        components = components[1:]
    return any(part.casefold() == 'private' for part in components)


def checked_path(value, *, must_exist=False):
    p = Path(value).expanduser().absolute()
    # macOS supplies these system aliases for otherwise ordinary temp paths.
    if p.parts[1:2] in (('tmp',), ('var',)):
        p = Path('/private').joinpath(*p.parts[1:])
    if has_private_component(p):
        raise OCRFailure('E_PRIVATE_PATH')
    resolved = p.resolve(strict=must_exist)
    if has_private_component(resolved):
        raise OCRFailure('E_PRIVATE_PATH')
    # An output or input through a symlink can silently cross workspace roots.
    if resolved != p:
        raise OCRFailure('E_SYMLINK_PATH')
    return resolved


def atomic_text(file, text):
    file = checked_path(file)
    partial = file.with_name(file.name + '.partial')
    if partial.is_symlink() or file.is_symlink():
        raise OCRFailure('E_SYMLINK_OUTPUT')
    with partial.open('w', encoding='utf-8') as stream:
        stream.write(text)
    partial.replace(file)


def write_json(file, value):
    atomic_text(file, json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def read_json(file):
    return json.loads(checked_path(file, must_exist=True).read_text(encoding='utf-8'))


def binary(name):
    for directory in ('/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin'):
        p = Path(directory) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def child_env(output):
    # Do not inherit HOME/TMPDIR/HF/XDG/proxy overrides. Libraries have explicit
    # private caches; no ambient temp path can escape the selected output.
    scratch = output / 'scratch'
    scratch.mkdir(mode=0o700, exist_ok=True)
    return {
        'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin',
        'HOME': str(HOME), 'LANG': 'en_AU.UTF-8', 'LC_CTYPE': 'en_AU.UTF-8',
        'TMPDIR': str(scratch), 'TMP': str(scratch), 'TEMP': str(scratch),
        'HF_HOME': str(HF_HOME), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
        'XDG_CACHE_HOME': str(scratch / 'cache'), 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_THREAD_LIMIT': '1', 'TOKENIZERS_PARALLELISM': 'false',
    }


def cached_snapshot():
    model_root = HF_HOME / 'hub' / ('models--' + MODEL.replace('/', '--'))
    snapshot = model_root / 'snapshots' / MODEL_REVISION
    if not all((snapshot / name).is_file() for name in ('config.json', 'model.safetensors', 'tokenizer.json')):
        raise OCRFailure('E_MODEL_CACHE_MISSING')
    return snapshot, MODEL_REVISION


def vision_helper(output=None):
    if not VISION_SOURCE.is_file():
        return None
    helper = VISION_CACHE / ('vision-ocr-' + digest(VISION_SOURCE)[:12])
    if helper.is_file() and os.access(helper, os.X_OK):
        return helper
    if output is None or binary('swiftc') is None:
        return None
    local = output / 'scratch' / helper.name
    if local.is_file() and os.access(local, os.X_OK):
        return local
    proc = subprocess.run([binary('swiftc'), '-O', '-module-cache-path', str(output / 'scratch' / 'swift-modules'),
                           str(VISION_SOURCE), '-o', str(local)],
                          capture_output=True, timeout=600, env=child_env(output))
    return local if proc.returncode == 0 and local.is_file() else None


def dependencies():
    snapshot = None
    try:
        _, snapshot = cached_snapshot()
    except OCRFailure:
        pass
    # find_spec checks installation without loading Metal or the model.
    modules = False
    if PYTHON.is_file():
        p = subprocess.run([str(PYTHON), '-I', '-B', '-c',
                            'import importlib.util;print(int(all(importlib.util.find_spec(x) is not None for x in ("mlx_vlm","pypdfium2","PIL"))))'],
                           capture_output=True, timeout=20, env={'PATH': '/usr/bin:/bin', 'HOME': str(HOME)})
        modules = p.returncode == 0 and p.stdout.strip() == b'1'
    result = {'python': PYTHON.is_file(), 'python_modules': modules,
              'cached_model': snapshot is not None, 'model_revision': snapshot,
              'vision': vision_helper() is not None or (VISION_SOURCE.is_file() and binary('swiftc') is not None),
              'tesseract': binary('tesseract') is not None,
              'pdfinfo': binary('pdfinfo') is not None}
    result['ready'] = all(result[k] for k in ('python', 'python_modules', 'cached_model', 'vision', 'tesseract', 'pdfinfo'))
    return result


def available_gib():
    proc = subprocess.run(['/usr/bin/vm_stat'], capture_output=True, timeout=5,
                          env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
    text = proc.stdout.decode('ascii', 'replace')
    size = re.search(r'page size of (\d+) bytes', text)
    if proc.returncode or not size:
        raise OCRFailure('E_MEMORY_UNKNOWN')
    counts = []
    for label in ('Pages free', 'Pages inactive', 'Pages purgeable'):
        value = re.search(re.escape(label) + r':\s+(\d+)', text)
        if not value:
            raise OCRFailure('E_MEMORY_UNKNOWN')
        counts.append(int(value.group(1)))
    return sum(counts) * int(size.group(1)) / 1024**3


def admit_memory(floor, wait):
    end = time.monotonic() + wait
    while available_gib() < floor:
        if time.monotonic() >= end:
            raise OCRFailure('E_MEMORY_BELOW_FLOOR')
        time.sleep(min(2, max(0, end - time.monotonic())))


def parse_pages(value, count):
    if value is None:
        return list(range(1, count + 1))
    selected = set()
    for part in value.split(','):
        match = re.fullmatch(r'\s*(\d+)(?:-(\d+))?\s*', part)
        if not match:
            raise OCRFailure('E_PAGES')
        first = int(match.group(1)); last = int(match.group(2) or first)
        if first < 1 or last < first or last > count:
            raise OCRFailure('E_PAGES')
        selected.update(range(first, last + 1))
    return sorted(selected)


def pdf_count(source, output):
    proc = subprocess.run([binary('pdfinfo'), str(source)], capture_output=True,
                          timeout=30, env=child_env(output))
    match = re.search(rb'^Pages:\s+(\d+)', proc.stdout, re.M)
    if proc.returncode or not match:
        raise OCRFailure('E_PDF_UNREADABLE')
    return int(match.group(1))


def page_paths(output, page):
    stem = output / 'pages' / f'page-{page:04d}'
    return stem.with_suffix('.raw.md'), stem.with_suffix('.md'), stem.with_suffix('.json')


def table_flags(text):
    flags = []
    has_html = bool(re.search(r'<table\b', text, re.I))
    has_md = bool(re.search(r'^\s*\|.*\|\s*$', text, re.M))
    if has_html or has_md:
        flags.append('table_requires_source_review')
    if has_html:
        for tag in ('table', 'tr', 'td', 'th'):
            if len(re.findall(r'<' + tag + r'\b[^>]*>', text, re.I)) != len(re.findall(r'</' + tag + r'\s*>', text, re.I)):
                flags.append('table_markup_unbalanced'); break
    if re.search(r'<img\b', text, re.I):
        flags.append('image_or_chart_not_transcribed')
    return flags


def plain(text):
    return unescape(re.sub(r'<[^>]*>', ' ', text)).lower()


def words(text):
    return set(re.findall(r'\b[^\W\d_]{4,}\b', plain(text)))


def numbers(text):
    return set(re.findall(r'(?<!\w)[+-]?\d+(?:[.,:/-]\d+)*(?:%|\b)', plain(text)))


def compare(text, reference):
    flags = table_flags(text)
    usable = [reference.get(x, {}) for x in ('vision', 'tesseract')]
    metrics = {}
    if any(x.get('status') != 'complete' for x in usable):
        flags.append('reference_reader_failed')
    else:
        common_words = words(usable[0]['text']) & words(usable[1]['text'])
        common_numbers = numbers(usable[0]['text']) & numbers(usable[1]['text'])
        missing_words = common_words - words(text)
        missing_numbers = common_numbers - numbers(text)
        recall = 1 - len(missing_words) / len(common_words) if common_words else None
        metrics.update(reference_shared_word_count=len(common_words), reference_missing_word_count=len(missing_words),
                       reference_shared_number_count=len(common_numbers), reference_missing_number_count=len(missing_numbers),
                       reference_word_recall=round(recall, 4) if recall is not None else None)
        # These are review thresholds, not measures of truth or clinical accuracy.
        if recall is not None and recall < .9:
            flags.append('reference_words_missing')
        if missing_numbers:
            flags.append('reference_numbers_disagree')
        if not common_words and not common_numbers:
            flags.append('reference_has_no_agreed_tokens')
    return sorted(set(flags)), metrics


def reference_read(image, output, page):
    env = child_env(output)
    result = {'page': page}
    started = time.monotonic()
    try:
        p = subprocess.run([binary('tesseract'), str(image), 'stdout', '-l', 'eng', '--psm', '6'],
                           capture_output=True, timeout=240, env=env)
        result['tesseract'] = {'status': 'complete' if p.returncode == 0 else 'failed',
                               'text': p.stdout.decode('utf-8', 'replace') if p.returncode == 0 else ''}
    except (OSError, subprocess.TimeoutExpired):
        result['tesseract'] = {'status': 'failed', 'text': ''}
    listing = output / 'scratch' / 'vision-list.txt'
    atomic_text(listing, str(image) + '\n')
    try:
        p = subprocess.run([str(vision_helper(output)), str(listing), '1'], capture_output=True, timeout=240, env=env)
        item = json.loads(p.stdout.decode().splitlines()[0]) if p.returncode == 0 else {}
        ok = bool('lines' in item and 'error' not in item)
        result['vision'] = {'status': 'complete' if ok else 'failed',
                            'text': '\n'.join(x['text'] for x in item.get('lines', [])),
                            'lines': item.get('lines', []), 'revision': item.get('revision')}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        result['vision'] = {'status': 'failed', 'text': ''}
    result['seconds'] = round(time.monotonic() - started, 3)
    write_json(output / 'references' / f'page-{page:04d}.json', result)
    return result


def assemble(output, manifest):
    records = []
    document = ['# OCR transcription, unreviewed', '',
                'Page numbers below are PDF page numbers. OCR and reader agreement do not establish source fidelity.',
                'Tables, handwriting, images and charts require source review. Never infer a blank cell means a negative finding.', '']
    for page in manifest['pages']:
        raw_file, text_file, record_file = page_paths(output, page)
        record = read_json(record_file) if record_file.exists() else {'page': page, 'status': 'pending', 'flags': []}
        records.append(record)
        document += [f'## PDF page {page}', '', f"OCR status: {record['status']}. Review flags: {', '.join(record.get('flags', [])) or 'none detected, unreviewed'}.", '']
        if text_file.exists():
            document += [checked_path(text_file, must_exist=True).read_text(), '']
        else:
            document += ['[No transcription available]', '']
    counts = Counter(x['status'] for x in records)
    review = [x['page'] for x in records if x.get('flags') or x['status'] != 'complete']
    status = {'schema': VERSION, 'updated_at': now(), 'source_sha256': manifest['source_sha256'],
              'document_pages': manifest['document_pages'], 'selected_pages': manifest['pages'],
              'counts': dict(counts), 'review_pages': review,
              'status': 'complete' if counts.get('complete', 0) == len(records) else 'incomplete',
              'meaning': 'complete means generation stopped normally, not that transcription is accurate',
              'document': str(output / 'document.md')}
    atomic_text(output / 'document.md', '\n'.join(document))
    write_json(output / 'status.json', status)
    return status


def worker(output):
    manifest = read_json(output / 'manifest.json')
    source = checked_path(manifest['source'], must_exist=True)
    if source == output or output in source.parents or digest(source) != manifest['source_sha256']:
        raise OCRFailure('E_WORKER_SOURCE')
    for folder in ('pages', 'references', 'scratch'):
        checked_path(output / folder, must_exist=True)
    if (manifest['config']['script_sha256'] != digest(SCRIPT)
            or not math.isfinite(manifest['config']['min_free_gib'])
            or manifest['config']['min_free_gib'] < 8):
        raise OCRFailure('E_WORKER_CONFIG')
    stop = threading.Event()

    def guard():
        while not stop.wait(1):
            try:
                admit_memory(manifest['config']['min_free_gib'], 0)
            except Exception:
                try:
                    write_json(output / 'worker-stop.json', {'error': 'E_MEMORY_GUARD', 'time': now()})
                finally:
                    # Logging failure must never disarm the independent guard.
                    os._exit(75)

    admit_memory(manifest['config']['min_free_gib'], 0)
    threading.Thread(target=guard, daemon=True).start()
    import pypdfium2 as pdfium
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    snapshot, revision = cached_snapshot()
    if revision != manifest['config']['model_revision']:
        raise OCRFailure('E_MODEL_CHANGED')
    # Keep a real machine reserve in addition to the host-memory watchdog.
    # MLX limit controls this worker's allocator; the watchdog is independent.
    allocator_budget = int((available_gib() - manifest['config']['min_free_gib']) * 1024**3)
    mx.set_memory_limit(max(1, allocator_budget))
    model, processor = load(str(snapshot))
    config = load_config(str(snapshot))
    formatted = apply_chat_template(processor, config, PROMPT, num_images=1, add_generation_prompt=True)
    document = pdfium.PdfDocument(str(source))
    if any(type(p) is not int or p < 1 or p > len(document) for p in manifest['pending_pages']):
        raise OCRFailure('E_WORKER_PAGES')
    try:
        for page_number in manifest['pending_pages']:
            admit_memory(manifest['config']['min_free_gib'], 0)
            raw_file, text_file, record_file = page_paths(output, page_number)
            image_file = output / 'scratch' / f'page-{page_number:04d}.png'
            record = {'page': page_number, 'status': 'running', 'started_at': now(), 'flags': []}
            write_json(record_file, record)
            bitmap = page = image = result = None
            try:
                page = document[page_number - 1]
                bitmap = page.render(scale=manifest['config']['dpi'] / 72)
                image = bitmap.to_pil().convert('RGB')
                image.save(image_file, format='PNG')
                image.close(); image = None
                bitmap.close(); bitmap = None
                page.close(); page = None
                reference = reference_read(image_file, output, page_number)
                started = time.monotonic()
                # No conversation/KV cache is passed from another page.
                result = generate(model, processor, formatted, image=str(image_file),
                                  max_tokens=manifest['config']['max_tokens'], temperature=0.0,
                                  enable_thinking=False, verbose=False)
                text = result.text.strip()
                atomic_text(raw_file, result.text + '\n')
                atomic_text(text_file, text + '\n')
                flags, metrics = compare(text, reference)
                complete = result.finish_reason == 'stop' and bool(text)
                if not complete:
                    flags.append('generation_incomplete')
                record.update(status='complete' if complete else 'incomplete', flags=sorted(set(flags)),
                              finish_reason=result.finish_reason, generation_tokens=int(result.generation_tokens),
                              prompt_tokens=int(result.prompt_tokens), output_characters=len(text),
                              inference_seconds=round(time.monotonic() - started, 3),
                              raw_sha256=digest(raw_file), text_sha256=digest(text_file), **metrics)
            except Exception as exc:
                record.update(status='failed', error_type=type(exc).__name__, flags=['page_failed'])
            finally:
                for obj in (image, bitmap, page):
                    if obj is not None:
                        obj.close()
                image_file.unlink(missing_ok=True)
                result = None
                gc.collect(); mx.clear_cache()
                record['finished_at'] = now()
                write_json(record_file, record)
                assemble(output, manifest)
    finally:
        document.close(); stop.set()
    return 0


def run(args):
    source = checked_path(args.source, must_exist=True)
    output = checked_path(args.output)
    if not source.is_file() or source.suffix.lower() != '.pdf':
        raise OCRFailure('E_SOURCE_PDF')
    if output == source or output in source.parents:
        raise OCRFailure('E_OUTPUT_CONTAINS_SOURCE')
    if output.exists() and not args.resume:
        raise OCRFailure('E_OUTPUT_EXISTS_USE_RESUME_OR_NEW_DIRECTORY')
    if (not math.isfinite(args.min_free_gib) or args.min_free_gib < 8
            or not math.isfinite(args.wait_seconds) or not 0 <= args.wait_seconds <= 3600
            or not 72 <= args.dpi <= 400 or not 256 <= args.max_tokens <= 16384):
        raise OCRFailure('E_CONFIG_RANGE')
    deps = dependencies()
    if not deps['ready']:
        print(json.dumps({'error': 'E_DEPENDENCIES', 'dependencies': deps}))
        return 2
    output.mkdir(parents=True, mode=0o700, exist_ok=args.resume)
    # Existing directories and all their children must be owned by this run.
    manifest_file = output / 'manifest.json'
    if args.resume and not manifest_file.is_file():
        raise OCRFailure('E_RESUME_MANIFEST_MISSING')
    for current, dirs, files in os.walk(output, followlinks=False):
        for name in dirs + files:
            checked_path(Path(current) / name, must_exist=True)
    lock_file = output / 'run.lock'
    if lock_file.is_symlink():
        raise OCRFailure('E_SYMLINK_OUTPUT')
    with lock_file.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise OCRFailure('E_RUN_ACTIVE')
        for folder in ('pages', 'references', 'scratch'):
            (output / folder).mkdir(mode=0o700, exist_ok=True)
        if vision_helper(output) is None:
            raise OCRFailure('E_VISION_HELPER')
        count = pdf_count(source, output)
        pages = parse_pages(args.pages, count)
        config = {'model': MODEL, 'model_revision': deps['model_revision'], 'dpi': args.dpi,
                  'max_tokens': args.max_tokens, 'min_free_gib': args.min_free_gib,
                  'script_sha256': digest(SCRIPT), 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
                  'vision_source_sha256': digest(VISION_SOURCE)}
        identity = {'schema': VERSION, 'source': str(source), 'source_sha256': digest(source),
                    'document_pages': count, 'pages': pages, 'config': config}
        if args.resume:
            prior = read_json(manifest_file)
            if any(prior.get(key) != value for key, value in identity.items()):
                raise OCRFailure('E_RESUME_SOURCE_OR_CONFIG_CHANGED')
        pending = []
        for page in pages:
            raw_file, text_file, record_file = page_paths(output, page)
            previous = read_json(record_file) if record_file.exists() else {}
            done = previous.get('status') == 'complete' and raw_file.is_file() and text_file.is_file()
            incomplete = previous.get('status') == 'incomplete' and raw_file.is_file() and text_file.is_file()
            if done or incomplete:
                if previous.get('raw_sha256') != digest(raw_file) or previous.get('text_sha256') != digest(text_file):
                    raise OCRFailure('E_SAVED_OUTPUT_CHANGED')
            if not done and not (incomplete and not args.retry_incomplete):
                pending.append(page)
        manifest = {**identity, 'updated_at': now(), 'pending_pages': pending}
        write_json(manifest_file, manifest)
        assemble(output, manifest)
        if pending:
            admit_memory(args.min_free_gib, args.wait_seconds)
            with (output / 'worker.log').open('ab') as log:
                proc = subprocess.run([str(PYTHON), '-I', '-B', str(SCRIPT), '_worker', '--output', str(output)],
                                      stdout=log, stderr=log, env=child_env(output), pass_fds=(lock.fileno(),))
            if proc.returncode:
                for page in pending:
                    record_file = page_paths(output, page)[2]
                    record = read_json(record_file) if record_file.exists() else {'page': page}
                    if record.get('status') in (None, 'running'):
                        record.update(status='failed', error_type='WorkerStopped', flags=['worker_stopped'], finished_at=now())
                        write_json(record_file, record)
        status = assemble(output, manifest)
        print(json.dumps({'status': status['status'], 'counts': status['counts'], 'review_pages': status['review_pages'],
                          'selected_pages': len(pages), 'document_pages': count, 'output': str(output)}))
        return 0 if status['status'] == 'complete' else 3


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('check', help='Check installed offline dependencies without loading a model')
    status = sub.add_parser('status', help='Read saved run status without inference')
    status.add_argument('--output', required=True)
    run_parser = sub.add_parser('run', help='Transcribe a PDF into a new output folder')
    run_parser.add_argument('--source', required=True)
    run_parser.add_argument('--output', required=True)
    run_parser.add_argument('--pages', help='1-based PDF pages, e.g. 1,3-5; default all pages')
    run_parser.add_argument('--resume', action='store_true')
    run_parser.add_argument('--retry-incomplete', action='store_true')
    run_parser.add_argument('--dpi', type=int, default=200)
    run_parser.add_argument('--max-tokens', type=int, default=4096)
    run_parser.add_argument('--min-free-gib', type=float, default=8)
    run_parser.add_argument('--wait-seconds', type=float, default=0)
    private = sub.add_parser('_worker', help=argparse.SUPPRESS)
    private.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'check':
            result = dependencies(); print(json.dumps(result)); return 0 if result['ready'] else 2
        if args.action == 'status':
            result = read_json(checked_path(args.output, must_exist=True) / 'status.json')
            print(json.dumps(result)); return 0
        if args.action == '_worker':
            return worker(checked_path(args.output, must_exist=True))
        return run(args)
    except OCRFailure as exc:
        print(json.dumps({'error': str(exc)})); return 2
    except Exception as exc:
        print(json.dumps({'error': 'E_RUN', 'error_type': type(exc).__name__})); return 2


if __name__ == '__main__':
    sys.exit(main())
