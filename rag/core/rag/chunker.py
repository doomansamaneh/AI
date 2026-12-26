"""Incremental Markdown chunker. Keep running to synchronize source changes."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / 'products' / 'landa' / 'knowledge_base' / 'sources'
OUTPUT = BASE / 'data' / 'landa' / 'chunks'
VERSION = 6
MAX_CHARS = 1400
OVERLAP = 180
INTERVAL = 2.0
HEADING = re.compile(r'^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$')
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
RULE = re.compile(r'^\s*(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$')
LIST_ITEM = re.compile(r'^(\s*)(?:\d+[.)]|[-+*])\s+')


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
            entries.append((list(headings), 'heading', None))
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
        item = LIST_ITEM.match(line)
        is_item = item is not None
        item_indent = len(item[1].expandtabs(4)) if item else 0
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if not nxt.strip():
                # Blank lines inside a nested list do not detach its children.
                following = i + 1
                while following < len(lines) and not lines[following].strip():
                    following += 1
                if (is_item and following < len(lines)
                        and len(lines[following]) - len(lines[following].lstrip(' ')) > item_indent):
                    block.extend(lines[i:following])
                    i = following
                    continue
                break
            next_item = LIST_ITEM.match(nxt)
            if is_item and len(nxt.expandtabs(4)) - len(nxt.expandtabs(4).lstrip()) > item_indent:
                block.append(nxt)
                i += 1
                continue
            if (HEADING.match(nxt) or FENCE.match(nxt) or RULE.fullmatch(nxt)
                    or (i + 1 < len(lines) and table_row(nxt) and separator(lines[i + 1]))
                    or next_item):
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
        # Every heading starts a new section, including repeated heading titles.
        if kind == 'heading':
            flush()
            continue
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
        budget = max(1, MAX_CHARS - len(prefix(h)) - 2)
        if kind == 'step':
            # Keep each parent step and its children together, preserving indentation.
            # A large list item is flagged oversized instead of losing its condition.
            if current and len(current) + len(value) + 2 > budget:
                flush()
            current_headings = h
            if len(value) > budget:
                emit(value, h, 'text')
            else:
                current = current + '\n\n' + value if current else value
            continue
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


def discover_sources():
    """Abort an incomplete scan before updating or pruning any output."""
    def scan_error(error):
        raise error

    paths = []
    for folder, directories, filenames in os.walk(SOURCE, onerror=scan_error):
        for name in filenames:
            path = Path(folder) / name
            if path.suffix.lower() in {'.md', '.txt'}:
                paths.append(path)
    return sorted(paths)


def sync(force=False, settle_seconds=0, allow_empty=False):
    if not SOURCE.is_dir():
        raise FileNotFoundError(f'Source folder unavailable: {SOURCE}')
    # Finish discovery before deleting any old outputs.
    paths = discover_sources()
    if not paths and not allow_empty:
        raise OSError('No Markdown or text sources found; outputs preserved. Use --allow-empty to authorize an empty build.')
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
    failures, pending = [], []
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
                pending.append(rel)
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
                    pending.append(rel)
                    continue
            records = chunks(raw.decode('utf-8-sig'), rel)
            data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode('utf-8')
            atomic_write(dest, data)
            new[rel] = {'fingerprint': fingerprint, 'output_hash': digest(data), 'chunks': len(records)}
            _pending.pop(rel, None)
            changed += 1
            print(f'Updated: {rel} ({len(records)} chunks)', flush=True)
        except (OSError, UnicodeError) as error:
            failures.append(rel)
            print(f'Error: {rel}: {error}; keeping previous output and retrying.', flush=True)
    # Only the previous manifest establishes ownership of an obsolete output.
    for rel in old:
        if rel not in seen:
            dest = OUTPUT / (rel + '.jsonl')
            if (Path(rel).is_absolute() or '..' in Path(rel).parts
                    or not rel.lower().endswith(('.md', '.txt'))
                    or not dest.resolve().is_relative_to(OUTPUT.resolve())):
                new[rel] = old[rel]
                failures.append(rel)
                print(f'Error: unsafe manifest path: {rel}; output preserved.', flush=True)
                continue
            try:
                existed = dest.exists()
                dest.unlink(missing_ok=True)
                if existed:
                    changed += 1
                    print(f'Removed: {rel}', flush=True)
            except OSError as error:
                new[rel] = old[rel]
                failures.append(rel)
                print(f'Error: removing {rel}: {error}; retrying.', flush=True)
    for rel in list(_pending):
        if rel not in seen:
            _pending.pop(rel, None)
    if old != new or not manifest_path.exists() or force:
        atomic_write(manifest_path, json.dumps({'version': VERSION, 'files': new}, ensure_ascii=False, indent=2).encode('utf-8'))
    if failures or (pending and not settle_seconds):
        raise OSError(f'Incomplete synchronization: {len(failures)} failed, {len(pending)} pending.')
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
    parser.add_argument('--allow-empty', action='store_true',
                        help='Allow a build with no sources and remove previously managed outputs.')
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
            try:
                sync(force=args.rebuild, allow_empty=args.allow_empty)
            except OSError as error:
                if args.once:
                    raise
                print(f'Sync error: {error}; retrying.', flush=True)
            if args.once:
                return 0
            print('Watching source folder. Keep this window open; Ctrl+C to stop.', flush=True)
            while True:
                time.sleep(args.interval)
                try:
                    sync(settle_seconds=min(1.0, args.interval), allow_empty=args.allow_empty)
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
