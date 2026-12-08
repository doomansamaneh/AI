"""Incremental Markdown chunker. Keep running to synchronize source changes."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / 'products' / 'landa' / 'knowledge_base' / 'sources'
OUTPUT = BASE / 'data' / 'landa' / 'chunks'
VERSION = 3
MAX_CHARS = 1400
OVERLAP = 180
INTERVAL = 2.0
HEADING = re.compile(r'^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$')
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
RULE = re.compile(r'^\s*(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table_row(line):
    return line.strip().startswith('|') and '|' in line.strip()[1:]


def separator(line):
    return table_row(line) and all(re.fullmatch(r'\s*:?-{3,}:?\s*', x)
                                      for x in line.strip().strip('|').split('|'))


def split_long(text, limit):
    """Prefer sentence boundaries; use whitespace only for oversized sentences."""
    while len(text) > limit:
        ends = [m.end() for m in re.finditer(r'[.!?؟؛。](?:\s+|$)', text[:limit + 1])
                if m.end() <= limit]
        cut = ends[-1] if ends else max(text.rfind('\n', 0, limit + 1),
                                        text.rfind(' ', 0, limit + 1))
        if cut < 1:
            cut = limit
        yield text[:cut].strip()
        text = text[cut:].lstrip()
    if text.strip():
        yield text.strip()


def chunks(text, source):
    lines = text.splitlines()
    headings, entries = [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or RULE.fullmatch(line):
            i += 1
            continue
        fence = FENCE.match(line)
        if fence:
            block = [line]
            i += 1
            while i < len(lines):
                current = lines[i]
                block.append(current)
                i += 1
                close = FENCE.match(current)
                if (close and close[1][0] == fence[1][0]
                        and len(close[1]) >= len(fence[1]) and not close[2].strip()):
                    break
            entries.append((list(headings), 'code', '\n'.join(block)))
            continue
        heading = HEADING.match(line)
        if heading:
            level = len(heading[1])
            headings = [(l, t) for l, t in headings if l < level]
            headings.append((level, heading[2]))
            i += 1
            continue
        if i + 1 < len(lines) and table_row(line) and separator(lines[i + 1]):
            header = line + '\n' + lines[i + 1]
            i += 2
            rows = []
            while i < len(lines) and table_row(lines[i]):
                rows.append(lines[i])
                i += 1
            entries.append((list(headings), 'table', (header, rows)))
            continue
        block = [line]
        is_item = bool(re.match(r'^\s*(?:\d+[.)]|[-+*])\s+', line))
        i += 1
        while i < len(lines) and lines[i].strip():
            nxt = lines[i]
            if (HEADING.match(nxt) or FENCE.match(nxt) or RULE.fullmatch(nxt)
                    or (i + 1 < len(lines) and table_row(nxt) and separator(lines[i + 1]))
                    or re.match(r'^\s*(?:\d+[.)]|[-+*])\s+', nxt)):
                break
            block.append(nxt)
            i += 1
        entries.append((list(headings), 'step' if is_item else 'text', '\n'.join(block)))

    result = []
    current, current_headings = '', []

    def prefix(h):
        return '\n'.join('#' * level + ' ' + title for level, title in h)

    def emit(body, h, kind):
        content = (prefix(h) + '\n\n' + body).strip()
        if not body.strip():
            return
        index = len(result)
        result.append({'id': digest(f'{source}:{index}'.encode()), 'source': source,
                       'index': index, 'headings': [t for _, t in h], 'type': kind,
                       'text': content, 'characters': len(content),
                       'content_hash': digest(content.encode()),
                       'category': source.split('/')[0] if '/' in source else '',
                       'oversized': len(content) > MAX_CHARS})

    def flush():
        nonlocal current
        if current:
            emit(current, current_headings, 'text')
            current = ''

    for h, kind, value in entries:
        # Structural blocks remain intact; explicitly flag oversized rows/code.
        if kind in ('table', 'code'):
            flush()
            if kind == 'code':
                emit(value, h, kind)
            else:
                header, rows = value
                body = header
                for row in rows:
                    if body != header and len(prefix(h)) + len(body) + len(row) + 3 > MAX_CHARS:
                        emit(body, h, 'table')
                        body = header
                    body += '\n' + row
                emit(body, h, 'table')
            continue
        if current and h != current_headings:
            # Keep short related subsections together with their own headings.
            extra = prefix(h) + '\n\n' + value
            common_root = h and current_headings and h[0] == current_headings[0]
            if common_root and len(current) < 400 and len(prefix(current_headings)) + len(current) + len(extra) + 4 <= MAX_CHARS:
                current += '\n\n' + extra
                continue
            flush()
        budget = max(1, MAX_CHARS - len(prefix(h)) - 2)
        # Oversized single steps/sentences require splitting; overlap complete sentences.
        parts = list(split_long(value, budget))
        for part in parts:
            if current and len(current) + len(part) + 2 > budget:
                previous = current
                flush()
                sentences = re.split(r'(?<=[.!?؟؛])\s+', previous)
                tail = sentences[-1] if sentences else ''
                if len(tail) <= OVERLAP and len(tail) + len(part) + 2 <= budget:
                    current = tail
            current_headings = h
            current = (current + '\n\n' + part).strip()
    flush()
    return result


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


_pending = {}


def sync(force=False, settle_seconds=0):
    if not SOURCE.is_dir():
        raise FileNotFoundError(f'Source folder unavailable: {SOURCE}')
    # Finish discovery before deleting any old outputs.
    paths = sorted(p for p in SOURCE.rglob('*') if p.is_file() and p.suffix.lower() in {'.md', '.txt'})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / '.manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        old = manifest.get('files', {}) if isinstance(manifest, dict) else {}
        if not isinstance(old, dict):
            old = {}
    except (OSError, ValueError):
        old = {}
    new, seen, changed = {}, set(), 0
    for path in paths:
        rel = path.relative_to(SOURCE).as_posix()
        seen.add(rel)
        dest = OUTPUT / (rel + '.jsonl')
        if not dest.resolve().is_relative_to(OUTPUT.resolve()):
            raise ValueError(f'Output outside output folder: {dest}')
        if rel in old:
            new[rel] = old[rel]
        try:
            before = path.stat()
            raw = path.read_bytes()
            after = path.stat()
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                continue
            fingerprint = digest(raw + f'{VERSION}:{MAX_CHARS}:{OVERLAP}'.encode())
            cached = old.get(rel, {})
            cached = cached if isinstance(cached, dict) else {}
            intact = dest.is_file() and cached.get('output_hash') == digest(dest.read_bytes())
            if not force and cached.get('fingerprint') == fingerprint and intact:
                _pending.pop(rel, None)
                continue
            now = time.monotonic()
            if settle_seconds and not force:
                if _pending.get(rel, (None,))[0] != fingerprint:
                    _pending[rel] = (fingerprint, now)
                if now - _pending[rel][1] < settle_seconds:
                    continue
            records = chunks(raw.decode('utf-8-sig'), rel)
            data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode('utf-8')
            atomic_write(dest, data)
            new[rel] = {'fingerprint': fingerprint, 'output_hash': digest(data), 'chunks': len(records)}
            _pending.pop(rel, None)
            changed += 1
            print(f'Updated: {rel} ({len(records)} chunks)', flush=True)
        except (OSError, UnicodeError) as error:
            print(f'Error: {rel}: {error}; keeping previous output and retrying.', flush=True)
    for dest in OUTPUT.rglob('*.jsonl'):
        rel = dest.relative_to(OUTPUT).as_posix()[:-6]
        if rel.lower().endswith(('.md', '.txt')) and rel not in seen:
            if dest.resolve().is_relative_to(OUTPUT.resolve()):
                dest.unlink(missing_ok=True)
                changed += 1
                print(f'Removed: {rel}', flush=True)
    for rel in list(_pending):
        if rel not in seen:
            _pending.pop(rel, None)
    if old != new or not manifest_path.exists() or force:
        atomic_write(manifest_path, json.dumps({'version': VERSION, 'files': new}, ensure_ascii=False, indent=2).encode('utf-8'))
    return changed


@contextmanager
def single_writer():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '.chunker.lock').open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if __import__('os').name == 'nt':
            import msvcrt
            lock, unlock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1), lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock, unlock = lambda: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB), lambda: fcntl.flock(handle, fcntl.LOCK_UN)
        try:
            lock()
        except OSError as error:
            raise RuntimeError('Another chunker is already running for this output folder.') from error
        try:
            yield
        finally:
            handle.seek(0)
            unlock()


def main():
    global SOURCE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--interval', type=float, default=INTERVAL)
    args = parser.parse_args()
    SOURCE, OUTPUT = args.source.resolve(), args.output.resolve()
    if SOURCE == OUTPUT or SOURCE.is_relative_to(OUTPUT) or OUTPUT.is_relative_to(SOURCE):
        parser.error('Source and output must be separate, non-nested folders.')
    if not 0 < args.interval < float('inf'):
        parser.error('--interval must be positive and finite.')
    try:
        if not SOURCE.is_dir():
            raise FileNotFoundError(SOURCE)
        with single_writer():
            print(f'Source: {SOURCE}\nOutput: {OUTPUT}', flush=True)
            sync(force=args.rebuild)
            if args.once:
                return 0
            print('Watching source folder. Keep this window open; Ctrl+C to stop.', flush=True)
            while True:
                time.sleep(args.interval)
                try:
                    sync(settle_seconds=min(1.0, args.interval))
                except (OSError, ValueError) as error:
                    print(f'Sync error: {error}; retrying.', flush=True)
    except KeyboardInterrupt:
        print('Stopped.', flush=True)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f'Error: {error}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
