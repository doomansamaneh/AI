import importlib.util
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

sys.stdout.reconfigure(encoding='utf-8')
script = Path(__file__).with_name('chunker.py')
spec = importlib.util.spec_from_file_location('chunker_test', script)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

assert m.chunks('# Title\n\n---', 'empty.md') == []
steps = '# Guide\n\n' + '\n'.join(f'{i}. ' + ('do the complete task ' * 9) for i in range(1, 21))
rows = m.chunks(steps, 'steps.md')
for line in steps.splitlines()[2:]:
    assert any(line.strip() in r['text'] for r in rows), line
assert all(r['characters'] <= m.MAX_CHARS for r in rows)
code = '# Guide\n\n```python\n' + 'print(1)\n' * 400 + '```'
assert m.chunks(code, 'code.md')[0]['oversized']
table = '# Guide\n\n| A | B |\n|---|---|\n' + '\n'.join('| item | ' + 'x' * 200 + ' |' for _ in range(20))
assert all('| A | B |\n|---|---|' in r['text'] for r in m.chunks(table, 'table.md'))

sections = '# Guide\n\n## Example 1\n\nFirst example.\n\n## Example 2\n\nSecond example.'
rows = m.chunks(sections, 'sections.md')
assert len(rows) == 2
assert rows[0]['headings'] == ['Guide', 'Example 1']
assert rows[1]['headings'] == ['Guide', 'Example 2']
assert 'Second example.' not in rows[0]['text']
assert 'First example.' not in rows[1]['text']

repeated = '# Guide\n\n## Example\n\nFirst body.\n\n## Example\n\nSecond body.'
rows = m.chunks(repeated, 'repeated.md')
assert len(rows) == 2
assert 'Second body.' not in rows[0]['text']
assert 'First body.' not in rows[1]['text']

nested = '# Guide\n\nIntroduction.\n\n## Method\n\nInstructions.\n\n### Details\n\nMore details.'
rows = m.chunks(nested, 'nested.md')
assert [r['headings'] for r in rows] == [
    ['Guide'], ['Guide', 'Method'], ['Guide', 'Method', 'Details']
]

list_text = '# Guide\n\n- Only if approved:\n\n    - Pay the invoice.\n      Keep the receipt.\n    - Notify accounts.\n- Next task.'
rows = m.chunks(list_text, 'nested_list.md')
assert any('- Only if approved:\n\n    - Pay the invoice.\n      Keep the receipt.\n    - Notify accounts.' in r['text'] for r in rows)
large_list = '- Only if approved:\n    - ' + 'Keep this condition. ' * 150
rows = m.chunks('# Guide\n\n' + large_list, 'large_list.md')
assert len(rows) == 1 and rows[0]['oversized']
assert large_list.rstrip() in rows[0]['text']

with tempfile.TemporaryDirectory(prefix='chunker-failure-test-') as tmp:
    root = Path(tmp)
    src, out = root/'source', root/'output'
    src.mkdir()
    document = src/'good.md'
    document.write_text('# Guide\n\nValid text.', encoding='utf-8')
    command = [sys.executable, '-B', str(script), '--source', str(src), '--output', str(out), '--once']
    assert subprocess.run(command, capture_output=True).returncode == 0
    saved = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}

    def incomplete_walk(*args, **kwargs):
        # A partial discovery must never authorize removal of unseen outputs.
        yield str(src), ['blocked'], []
        kwargs['onerror'](PermissionError('Simulated unreadable directory'))

    with patch.object(m, 'SOURCE', src), patch.object(m, 'OUTPUT', out), patch.object(m.os, 'walk', incomplete_walk):
        try:
            m.sync()
        except PermissionError:
            pass
        else:
            raise AssertionError('An incomplete scan must fail')
    assert saved == {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}

    document.write_bytes(b'\xff\xfe')
    (src/'new_bad.md').write_bytes(b'\xff')
    failed = subprocess.run(command, capture_output=True)
    assert failed.returncode != 0
    assert (out/'good.md.jsonl').read_bytes() == saved[Path('good.md.jsonl')]
    assert not (out/'new_bad.md.jsonl').exists()
    document.write_text('# Guide\n\nRecovered.', encoding='utf-8')
    (src/'new_bad.md').unlink()
    assert subprocess.run(command, capture_output=True).returncode == 0
print('REGRESSIONS: nested lists/incomplete scan/one-shot failure/recovery PASS')

with tempfile.TemporaryDirectory(prefix='chunker-v6-test-') as tmp:
    root = Path(tmp)
    src, out = root/'source', root/'output'
    src.mkdir()
    document = src/'managed.md'
    document.write_text('# Guide\n\nOriginal.', encoding='utf-8')
    command = [sys.executable, '-B', str(script), '--source', str(src), '--output', str(out), '--once']
    assert subprocess.run(command, capture_output=True).returncode == 0
    unmanaged = out/'unmanaged.md.jsonl'
    unmanaged.write_bytes(b'Unmanaged output')
    saved = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    document.unlink()
    rejected = subprocess.run(command, capture_output=True)
    assert rejected.returncode != 0
    assert saved == {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert subprocess.run(command + ['--allow-empty'], capture_output=True).returncode == 0
    assert not (out/'managed.md.jsonl').exists()
    assert unmanaged.read_bytes() == b'Unmanaged output'
    assert json.loads((out/'.manifest.json').read_text())['files'] == {}

    # A missing/corrupt manifest cannot authorize deletion of unrelated files.
    document.write_text('# Guide\n\nOriginal.', encoding='utf-8')
    (out/'.manifest.json').write_text('invalid', encoding='utf-8')
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert unmanaged.read_bytes() == b'Unmanaged output'
    manifest_bytes = (out/'.manifest.json').read_bytes()
    output_bytes = (out/'managed.md.jsonl').read_bytes()
    document.write_text('# Guide\n\nChanged.', encoding='utf-8')
    with patch.object(m, 'SOURCE', src), patch.object(m, 'OUTPUT', out):
        m._pending.clear()
        log = io.StringIO()
        with contextlib.redirect_stdout(log), patch.object(m.time, 'monotonic', return_value=10):
            assert m.sync(settle_seconds=1) == 0
        assert log.getvalue() == ''
        assert (out/'.manifest.json').read_bytes() == manifest_bytes
        assert (out/'managed.md.jsonl').read_bytes() == output_bytes
        with patch.object(m.time, 'monotonic', return_value=12):
            assert m.sync(settle_seconds=1) == 1
        assert 'Changed.' in (out/'managed.md.jsonl').read_text()
        m._pending.clear()
print('V6: empty-source guard/explicit cleanup/unmanaged outputs/pending PASS')

source = m.SOURCE
if not source.is_dir():
    raise FileNotFoundError(f'Corpus source folder unavailable: {source}')
paths = sorted(source.rglob('*.md'))
if not paths:
    raise ValueError(f'No Markdown files found in corpus source folder: {source}')
total = oversized = 0
for path in paths:
    rr = m.chunks(path.read_text(encoding='utf-8-sig'), path.relative_to(source).as_posix())
    total += len(rr)
    oversized += sum(r['oversized'] for r in rr)
    for r in rr:
        assert r['characters'] == len(r['text'])
        assert r['text'].strip()
print(f'CORPUS: {len(paths)} files, {total} chunks, {oversized} oversized flagged')

with tempfile.TemporaryDirectory(prefix='chunker-test-') as tmp:
    root = Path(tmp)
    src, out = root/'source', root/'output'
    src.mkdir()
    (src/'seed.md').write_text('# Seed\n\nKeep one source during deletion tests.', encoding='utf-8')
    command = [sys.executable, '-B', str(script), '--source', str(src), '--output', str(out), '--interval', '0.1']
    def wait_for(check):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            try:
                if check():
                    return
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        raise AssertionError('Timed out waiting for synchronization')
    with (root/'watch.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for(lambda: (out/'.manifest.json').exists())
            nested = src/'action'
            nested.mkdir()
            f = nested/'new.md'
            f.write_text('# New\n\nFirst version.', encoding='utf-8')
            dest = out/'action/new.md.jsonl'
            wait_for(dest.exists)
            f.write_text('# New\n\nRevised version.', encoding='utf-8')
            wait_for(lambda: 'Revised version.' in dest.read_text(encoding='utf-8'))
            dest.write_text('broken output', encoding='utf-8')
            wait_for(lambda: json.loads(dest.read_text(encoding='utf-8'))['text'].endswith('Revised version.'))
            # Invalid UTF-8 must keep the previous valid output.
            saved = dest.read_bytes()
            f.write_bytes(b'\xff\xfe')
            wait_for(lambda: 'Error: action/new.md:' in (root/'watch.log').read_text(encoding='utf-8'))
            assert dest.read_bytes() == saved
            f.write_text('# New\n\nRecovered.', encoding='utf-8')
            wait_for(lambda: 'Recovered.' in dest.read_text(encoding='utf-8'))
            f.rename(nested/'renamed.md')
            renamed = out/'action/renamed.md.jsonl'
            wait_for(lambda: renamed.exists() and not dest.exists())
            second = subprocess.run(command + ['--once'], capture_output=True)
            assert second.returncode != 0
            (nested/'renamed.md').unlink()
            wait_for(lambda: not renamed.exists())
            print('WATCH: create/edit/repair/invalid UTF-8 recovery/rename/delete/lock PASS')
            assert '0 failed, 1 pending' not in (root/'watch.log').read_text(encoding='utf-8')
        finally:
            process.terminate()
            process.wait(timeout=5)
    first = subprocess.run(command + ['--once'], capture_output=True)
    assert first.returncode == 0, first.stderr
print('ALL TESTS PASSED')
