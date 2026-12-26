"""Run from the project root: python -B -m core.embeddings --help."""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

from .index import build, file_lock, load_snapshot
from .credentials import get_api_key, save_key
from .provider import Client, Config
from .search import search


BASE = Path(__file__).resolve().parents[2]


def load_env(path):
    """Simple KEY=value file; existing process environment takes precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if not separator or not re.fullmatch(r'[A-Z][A-Z0-9_]*', key):
            raise ValueError('Invalid .env syntax. Use KEY=value without multiline values.')
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def launch():
    """Local terminal menu. User input is never interpolated into shell commands."""
    load_env(BASE / '.env')
    while True:
        print('\nLanda embedding and Hybrid search')
        print('1. Build/update vectors once\n2. Watch knowledge changes\n3. Hybrid search')
        print('4. Offline BM25 search\n5. Check chunks (no API)\n6. Save/replace encrypted API key\n0. Exit')
        choice = input('Choose: ').strip()
        if choice == '0':
            return 0
        if choice not in ('1', '2', '3', '4', '5', '6'):
            print('Choose a number from the menu.')
            continue
        if choice == '6':
            main(['save-key', '--ask-key'])
            continue
        if choice in ('1', '2', '3'):
            try:
                get_api_key()
            except RuntimeError as error:
                print(error)
                print('Enter the key once below; it will be encrypted for this Windows account.')
                if main(['save-key', '--ask-key']):
                    continue
        command = {'1': ['build'], '2': ['watch'], '3': ['search'],
                   '4': ['search', '--mode', 'bm25'], '5': ['check']}[choice]
        if choice in ('3', '4'):
            question = input('Question: ').strip()
            if not question:
                continue
            command.extend(['--query', question])
        main(command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'build', 'watch', 'search', 'save-key', 'launch'])
    parser.add_argument('--product', default='landa')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--chunks', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--query')
    parser.add_argument('--mode', choices=['hybrid', 'dense', 'bm25'], default='hybrid')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--category')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--ask-key', action='store_true', help='Show pasted key when saving it or using a one-off key.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'launch':
            return launch()
        if args.command == 'save-key':
            prompt = 'Paste Hibana API key (visible), then Enter: ' if args.ask_key else 'Hibana API key (hidden): '
            key = (input(prompt) if args.ask_key else getpass.getpass(prompt)).strip()
            save_key(key)
            print('API key saved with Windows current-user DPAPI encryption and restricted file permissions.')
            print('Future builds and searches read it automatically. No API request was sent.')
            return 0
        if not re.fullmatch(r'[a-z][a-z0-9_]*', args.product):
            raise ValueError('Product must use lowercase snake_case.')
        if not 0 < args.interval < float('inf') or args.top_k < 1:
            raise ValueError('Interval and top-k must be positive.')
        if args.command == 'search' and not (args.query or '').strip():
            raise ValueError('Search requires a nonempty --query.')
        load_env(BASE / '.env')
        source = (args.source or BASE / 'products' / args.product / 'knowledge_base/sources').resolve()
        chunks = (args.chunks or BASE / 'data' / args.product / 'chunks').resolve()
        output = (args.output or BASE / 'data' / args.product / 'embeddings').resolve()
        for first, second in [(source, chunks), (source, output), (chunks, output)]:
            if first == second or first.is_relative_to(second) or second.is_relative_to(first):
                raise ValueError('Source, chunks and embedding directories must be separate, non-nested paths.')
        if args.command == 'check':
            with file_lock(chunks / '.chunker.lock'):
                records, _ = load_snapshot(source, chunks)
            print(f'Validated {len(records)} current chunks. No embedding request sent.')
            return 0
        if args.command == 'search' and args.mode == 'bm25':
            results = search(output, args.query or '', mode='bm25', top_k=args.top_k, category=args.category)
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return 0
        config = Config(model=os.getenv('EMBEDDING_MODEL', 'qwen/qwen3-embedding-8b'),
                        base_url=os.getenv('EMBEDDING_BASE_URL', 'https://api-ai.hibanacloud.ir/v1'),
                        dimensions=int(os.getenv('EMBEDDING_DIMENSIONS', '4096')),
                        revision=os.getenv('EMBEDDING_REVISION', '1'))
        # Validate build inputs before asking for credentials or spending credit.
        if args.command == 'build':
            with file_lock(chunks / '.chunker.lock'):
                load_snapshot(source, chunks)
        if args.ask_key:
            key = input('Paste Hibana API key (visible), then Enter: ').strip()
        else:
            key = get_api_key()
        client = Client(config, key)
        if args.command == 'search':
            results = search(output, args.query or '', client, top_k=args.top_k,
                             mode=args.mode, category=args.category)
            print(json.dumps(results, ensure_ascii=False, indent=2))
        elif args.command == 'build':
            print(json.dumps(build(source, chunks, output, args.product, client)))
        else:
            print('Watching knowledge. Ctrl+C to stop.', flush=True)
            while True:
                try:
                    # The existing chunker remains the single source of chunk-generation logic.
                    result = subprocess.run([sys.executable, '-B', str(BASE/'core/rag/chunker.py'),
                                             '--source', str(source), '--output', str(chunks), '--once'],
                                            capture_output=True)
                    if result.returncode:
                        raise RuntimeError('Chunk synchronization failed or its writer is busy; active index kept.')
                    print(json.dumps(build(source, chunks, output, args.product, client)), flush=True)
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                    print(f'Update failed: {error}', flush=True)
                time.sleep(args.interval)
        print(f'API usage this run: {client.tokens} input tokens; reported cost {client.cost_rial} rial.')
        return 0
    except KeyboardInterrupt:
        print('Stopped. Last published index remains available.')
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, EOFError) as error:
        print(f'Error: {error}')
        return 1


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
