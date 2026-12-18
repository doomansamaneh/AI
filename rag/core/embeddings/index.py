"""Validated chunk snapshots, incremental vector cache, atomic publication."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import struct

from .provider import sha, unit_vector
from core.rag import chunker


@contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(handle, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError:
            raise RuntimeError(f'Another process holds {path.name}; stop it or retry later.') from None
        try:
            yield
        finally:
            handle.seek(0)
            release()


def safe_path(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError('Invalid source path in manifest.')
    rel = PurePosixPath(relative)
    target = root.joinpath(*rel.parts).resolve()
    if rel.is_absolute() or '..' in rel.parts or not target.is_relative_to(root.resolve()):
        raise ValueError('Manifest path escapes its root.')
    return target


def load_snapshot(source, chunks_dir):
    """Only consume a complete current build, including source bytes and output hashes."""
    if not source.is_dir() or not chunks_dir.is_dir():
        raise ValueError('Source/chunks directory missing. Run the chunker first.')
    manifest_raw = (chunks_dir / '.manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    if not isinstance(manifest, dict) or manifest.get('version') != chunker.VERSION:
        raise ValueError('Chunk manifest version is stale. Run the current chunker --once.')
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Empty or invalid chunk manifest; current search index preserved.')

    def scan_error(error):
        raise error

    discovered = set()
    for folder, dirs, names in os.walk(source, onerror=scan_error):
        for name in names:
            path = Path(folder) / name
            if path.suffix.lower() in ('.md', '.txt'):
                discovered.add(path.relative_to(source).as_posix())
    if discovered != set(files):
        raise ValueError('Source list differs from manifest. Synchronize chunks first.')
    records, signatures, ids = [], [], set()
    for relative, meta in sorted(files.items()):
        if not isinstance(meta, dict):
            raise ValueError('Invalid manifest entry.')
        source_path = safe_path(source, relative)
        output_path = safe_path(chunks_dir, relative + '.jsonl')
        raw = source_path.read_bytes()
        suffix = f'{chunker.VERSION}:{chunker.MAX_CHARS}:{chunker.OVERLAP}'.encode()
        data = output_path.read_bytes()
        if sha(raw + suffix) != meta.get('fingerprint') or sha(data) != meta.get('output_hash'):
            raise ValueError(f'Stale or damaged chunk output: {relative}. Run chunker --once.')
        rows = [json.loads(line) for line in data.decode('utf-8-sig').splitlines() if line.strip()]
        # Also catches output generated with a different algorithm but the same VERSION.
        if rows != chunker.chunks(raw.decode('utf-8-sig'), relative) or len(rows) != meta.get('chunks'):
            raise ValueError(f'Chunk records do not match current source/algorithm: {relative}.')
        for row in rows:
            if row['id'] in ids:
                raise ValueError('Duplicate chunk id.')
            ids.add(row['id'])
        records.extend(rows)
        signatures.append([relative, sha(raw), sha(data)])
    if (chunks_dir / '.manifest.json').read_bytes() != manifest_raw:
        raise ValueError('Chunks changed during validation; retry after synchronization.')
    if not records:
        raise ValueError('No nonempty chunks; current search index preserved.')
    signature = sha(manifest_raw + json.dumps(signatures).encode())
    return records, signature


def open_store(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS cache (
            profile TEXT, content_hash TEXT, vector BLOB NOT NULL,
            PRIMARY KEY(profile, content_hash));
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY, metadata TEXT NOT NULL, vector BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    ''')
    return db


def pack(vector):
    return struct.pack('<' + 'f' * len(vector), *vector)


def unpack(blob, dimensions):
    if len(blob) != 4 * dimensions:
        raise ValueError('Invalid cached vector size; restore the database or use a fresh output directory.')
    return unit_vector(list(struct.unpack('<' + 'f' * dimensions, blob)), dimensions)


def build(source, chunks_dir, output, product, client):
    config = client.config
    output.mkdir(parents=True, exist_ok=True)
    with file_lock(output / '.embedding.lock'):
        with file_lock(chunks_dir / '.chunker.lock'):
            records, signature = load_snapshot(source, chunks_dir)
        for row in records:
            if len(row['text'].encode('utf-8')) > config.max_input_bytes:
                raise ValueError(f'Chunk exceeds configured byte guard: {row["source"]}:{row["index"]}.')
        db = open_store(output / 'index.sqlite3')
        try:
            previous = db.execute('SELECT value FROM state WHERE key=?', ('active',)).fetchone()
            previous = json.loads(previous[0]) if previous else {}
            if (previous.get('source_signature') == signature
                    and previous.get('profile') == config.identity
                    and previous.get('product') == product
                    and db.execute('SELECT COUNT(*) FROM chunks').fetchone()[0] == len(records)):
                return {'chunks': len(records), 'new_embeddings': 0,
                        'cached_chunks': len(records), 'updated': False}
            vectors, missing = {}, {}
            for row in records:
                key = row['content_hash']
                if key in vectors or key in missing:
                    continue
                cached = db.execute('SELECT vector FROM cache WHERE profile=? AND content_hash=?',
                                    (config.identity, key)).fetchone()
                if cached:
                    vectors[key] = unpack(cached[0], config.dimensions)
                else:
                    missing[key] = row['text']
            pending = list(missing.items())
            for start in range(0, len(pending), 16):
                batch = pending[start:start + 16]
                embeddings = client.embed([text for _, text in batch])
                if len(embeddings) != len(batch):
                    raise ValueError('Embedding batch count mismatch.')
                validated = [unit_vector(v, config.dimensions) for v in embeddings]
                # Committed batches survive interrupted runs, but are not published as search results.
                with db:
                    for (key, _), vector in zip(batch, validated):
                        db.execute('INSERT OR REPLACE INTO cache VALUES (?, ?, ?)',
                                   (config.identity, key, pack(vector)))
                        vectors[key] = vector
                print(f'Embedded {min(start + 16, len(pending))}/{len(pending)} changed texts.', flush=True)
            # Recheck sources before publication. Hold the chunker lock until the commit.
            with file_lock(chunks_dir / '.chunker.lock'):
                _, current_signature = load_snapshot(source, chunks_dir)
                if current_signature != signature:
                    raise ValueError('Knowledge changed during embedding; cached vectors kept. Retry build.')
                state = {'profile': config.identity, 'model': config.model, 'base_url': config.base_url,
                         'dimensions': config.dimensions, 'revision': config.revision,
                         'product': product, 'source_signature': signature,
                         'published_at': datetime.now(timezone.utc).isoformat(), 'chunks': len(records)}
                with db:
                    db.execute('DELETE FROM chunks')
                    for row in records:
                        metadata = dict(row, product=product)
                        identity = sha(f'{product}:{row["source"]}:{row["index"]}'.encode())
                        metadata['id'] = identity
                        db.execute('INSERT INTO chunks VALUES (?, ?, ?)',
                                   (identity, json.dumps(metadata, ensure_ascii=False), pack(vectors[row['content_hash']])))
                    db.execute('INSERT OR REPLACE INTO state VALUES (?, ?)', ('active', json.dumps(state)))
            return {'chunks': len(records), 'new_embeddings': len(missing),
                    'cached_chunks': sum(r['content_hash'] not in missing for r in records), 'updated': True}
        finally:
            db.close()


def read_index(output, include_vectors=True):
    path = output / 'index.sqlite3'
    if not path.is_file():
        raise ValueError('No published index. Run build first.')
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('BEGIN')
        row = db.execute('SELECT value FROM state WHERE key=?', ('active',)).fetchone()
        if row is None:
            raise ValueError('No completed build is available yet.')
        state = json.loads(row[0])
        if include_vectors:
            records = [(json.loads(meta), unpack(vector, state['dimensions']))
                       for meta, vector in db.execute('SELECT metadata, vector FROM chunks ORDER BY id')]
        else:
            records = [(json.loads(meta), None)
                       for meta, in db.execute('SELECT metadata FROM chunks ORDER BY id')]
        return state, records
    finally:
        db.close()
