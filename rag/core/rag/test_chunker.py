import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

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

source = Path('E:/RAG_Project/RAG_Knowledge')
total = oversized = 0
for path in source.rglob('*.md'):
    rr = m.chunks(path.read_text(encoding='utf-8-sig'), path.relative_to(source).as_posix())
    total += len(rr)
    oversized += sum(r['oversized'] for r in rr)
    for r in rr:
        assert r['characters'] == len(r['text'])
        assert r['text'].strip()
print(f'CORPUS: {total} chunks, {oversized} oversized flagged')

with tempfile.TemporaryDirectory(prefix='chunker-test-') as tmp:
    root = Path(tmp)
    src, out = root/'source', root/'output'
    src.mkdir()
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
            time.sleep(0.4)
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
        finally:
            process.terminate()
            process.wait(timeout=5)
    first = subprocess.run(command + ['--once'], capture_output=True)
    assert first.returncode == 0, first.stderr
print('ALL TESTS PASSED')
