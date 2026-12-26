"""Offline regression tests. All indexes/sources live in temporary directories."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from core.embeddings.index import build, file_lock, read_index, safe_path
from core.embeddings.provider import Client, Config
from core.embeddings.search import search, tokenize
from core.rag import chunker


class FakeClient:
    def __init__(self):
        self.config = Config(model='offline-test', dimensions=3)
        self.calls = []
        self.queries = []
        self.fail_at = None
        self.on_embed = None

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail_at == len(self.calls):
            raise RuntimeError('Simulated service interruption')
        if self.on_embed:
            self.on_embed()
        return [self.vector(text) for text in texts]

    def query(self, text):
        self.queries.append(text)
        return self.vector(text)

    @staticmethod
    def vector(text):
        if any(term in text for term in ('bank', 'deposit', 'بانک', 'واریز')):
            return [1.0, 0.0, 0.0]
        if any(term in text for term in ('warehouse', 'stock', 'انبار')):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='rag_embeddings_')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source, self.chunks, self.output = root/'sources', root/'chunks', root/'embeddings'
        self.source.mkdir()
        self.write('action/bank.md', '# Bank\n\nDeposit money in the bank. Account 10102.')
        self.write('reference/warehouse.md', '# Warehouse\n\nStock and warehouse inventory.')
        self.client = FakeClient()
        self.sync()

    def write(self, name, text):
        path = self.source/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')

    def sync(self):
        with patch.object(chunker, 'SOURCE', self.source), patch.object(chunker, 'OUTPUT', self.chunks):
            with redirect_stdout(StringIO()):
                chunker.sync()

    def build(self):
        with redirect_stdout(StringIO()):
            return build(self.source, self.chunks, self.output, 'landa', self.client)

    def test_incremental_edit_add_delete_and_unchanged_publication(self):
        self.assertEqual(self.build()['new_embeddings'], 2)
        first_state, _ = read_index(self.output)
        self.assertFalse(self.build()['updated'])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(first_state, read_index(self.output)[0])
        self.write('action/bank.md', '# Bank\n\nA changed bank instruction.')
        self.write('action/person.md', '# Person\n\nCreate a person.')
        (self.source/'reference/warehouse.md').unlink()
        self.sync()
        result = self.build()
        self.assertEqual(result['chunks'], 2)
        self.assertEqual(result['new_embeddings'], 2)
        _, rows = read_index(self.output)
        self.assertEqual({row['source'] for row, _ in rows}, {'action/bank.md', 'action/person.md'})
        self.assertTrue(all(row['product'] == 'landa' for row, _ in rows))
        self.assertFalse(search(self.output, 'stock', mode='bm25'))

    def test_renamed_identical_content_reuses_cache(self):
        self.build()
        before = len(self.client.calls)
        (self.source/'action/bank.md').rename(self.source/'action/renamed.md')
        self.sync()
        self.assertEqual(self.build()['new_embeddings'], 0)
        self.assertEqual(len(self.client.calls), before)
        self.assertIn('action/renamed.md', {r['source'] for r, _ in read_index(self.output)[1]})

    def test_failure_retains_published_index_and_resumes_cached_batches(self):
        self.build()
        previous = read_index(self.output)
        for i in range(18):
            self.write(f'action/extra_{i}.md', f'# Extra {i}\n\nUnique guidance number {i}.')
        self.sync()
        self.client.calls.clear()
        self.client.fail_at = 2
        with self.assertRaises(RuntimeError):
            self.build()
        self.assertEqual(read_index(self.output), previous)
        self.assertEqual([len(x) for x in self.client.calls], [16, 2])
        self.client.calls.clear()
        self.client.fail_at = None
        result = self.build()
        self.assertEqual(result['new_embeddings'], 2)
        self.assertEqual([len(x) for x in self.client.calls], [2])
        self.assertEqual(len(read_index(self.output)[1]), 20)

    def test_stale_source_rejected_before_api(self):
        self.build()
        previous = read_index(self.output)
        self.write('action/bank.md', '# Bank\n\nUnsynchronized edit.')
        self.client.calls.clear()
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.build()
        self.assertEqual(self.client.calls, [])
        self.assertEqual(read_index(self.output), previous)

    def test_edit_during_api_prevents_publication(self):
        self.build()
        previous = read_index(self.output)
        self.write('action/bank.md', '# Bank\n\nFirst updated version.')
        self.sync()
        self.client.on_embed = lambda: self.write('action/bank.md', '# Bank\n\nEdited during request.')
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(read_index(self.output), previous)

    def test_sql_failure_rolls_back_whole_active_collection(self):
        self.build()
        previous = read_index(self.output)
        self.write('action/bank.md', '# Bank\n\nAnother bank instruction.')
        self.sync()
        db = sqlite3.connect(self.output/'index.sqlite3')
        db.execute("CREATE TRIGGER reject_insert BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT, 'test failure'); END")
        db.commit()
        db.close()
        with self.assertRaises(sqlite3.IntegrityError):
            self.build()
        self.assertEqual(read_index(self.output), previous)

    def test_reader_sees_previous_snapshot_while_embedding_runs(self):
        self.build()
        previous = read_index(self.output)
        self.write('action/bank.md', '# Bank\n\nNew bank information.')
        self.sync()
        self.client.on_embed = lambda: self.assertEqual(read_index(self.output), previous)
        self.build()
        self.assertNotEqual(read_index(self.output)[0], previous[0])

    def test_corrupt_output_and_empty_manifest_rejected(self):
        self.build()
        previous = read_index(self.output)
        (self.chunks/'action/bank.md.jsonl').write_text('broken', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.build()
        (self.chunks/'.manifest.json').write_text(json.dumps({'version': chunker.VERSION, 'files': {}}))
        with self.assertRaisesRegex(ValueError, 'Empty'):
            self.build()
        self.assertEqual(read_index(self.output), previous)

    def test_wrong_version_rejected(self):
        path = self.chunks/'.manifest.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        manifest['version'] -= 1
        path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'version'):
            self.build()
        self.assertEqual(self.client.calls, [])

    def test_config_change_forces_new_vectors_and_query_guard(self):
        self.build()
        self.client.config = replace(self.client.config, revision='2')
        with self.assertRaisesRegex(ValueError, 'configuration'):
            search(self.output, 'bank', self.client)
        self.assertEqual(self.client.queries, [])
        self.assertEqual(self.build()['new_embeddings'], 2)

    def test_bm25_offline_exact_code_category_and_hybrid(self):
        self.build()
        rows = search(self.output, '۱۰۱۰۲', mode='bm25')
        self.assertEqual(rows[0]['source'], 'action/bank.md')
        rows = search(self.output, 'deposit', self.client, mode='hybrid')
        self.assertEqual(rows[0]['source'], 'action/bank.md')
        rows = search(self.output, 'stock', self.client, mode='dense')
        self.assertEqual(rows[0]['source'], 'reference/warehouse.md')
        self.assertFalse(search(self.output, 'bank', mode='bm25', category='reference'))
        self.assertEqual(len(self.client.queries), 2)

    def test_lock_excludes_other_writer(self):
        with file_lock(self.output/'.embedding.lock'):
            with self.assertRaises(RuntimeError):
                self.build()

    def test_byte_guard_before_api(self):
        self.client.config = replace(self.client.config, max_input_bytes=3)
        with self.assertRaisesRegex(ValueError, 'byte guard'):
            self.build()
        self.assertEqual(self.client.calls, [])

    def test_product_ids_are_namespaced(self):
        self.build()
        ids = {row['id'] for row, _ in read_index(self.output)[1]}
        other = self.output.parent/'other'
        with redirect_stdout(StringIO()):
            build(self.source, self.chunks, other, 'gamma_desk', self.client)
        self.assertFalse(ids & {row['id'] for row, _ in read_index(other)[1]})

    def test_cli_check_is_offline(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, '-B', '-m', 'core.embeddings', 'check',
                                 '--source', str(self.source), '--chunks', str(self.chunks),
                                 '--output', str(self.output)], cwd=root, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        self.assertIn(b'Validated 2 current chunks', result.stdout)

    def test_watch_runs_real_chunker_then_updates_changed_text(self):
        import core.embeddings.__main__ as cli
        argv = ['embeddings', 'watch', '--source', str(self.source), '--chunks', str(self.chunks),
                '--output', str(self.output), '--interval', '0.1']
        turns = []

        def between_cycles(interval):
            turns.append(interval)
            if len(turns) == 1:
                self.write('action/bank.md', '# Bank\n\nChanged during watcher pause.')
            else:
                raise KeyboardInterrupt

        with patch.object(sys, 'argv', argv), patch.object(cli, 'load_env'):
            with patch.dict(os.environ, {'HIBANA_API_KEY': 'offline-test-key'}):
                with patch.object(cli, 'Client', return_value=self.client):
                    with patch.object(cli.time, 'sleep', side_effect=between_cycles):
                        with redirect_stdout(StringIO()):
                            self.assertEqual(cli.main(), 0)
        self.assertEqual(len(self.client.calls), 2)
        self.assertIn('Changed during watcher pause.',
                      next(row['text'] for row, _ in read_index(self.output)[1] if row['source'] == 'action/bank.md'))

    def test_manifest_path_cannot_escape_root(self):
        for path in ('../outside.md', '/outside.md', '..\\outside.md'):
            with self.assertRaises(ValueError):
                safe_path(self.source, path)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.client = Client(Config(dimensions=2), 'fake-key-not-a-real-credential')
        self.addCleanup(patch.stopall)
        patch('core.embeddings.provider.time.sleep').start()

    def response(self, vectors, **extra):
        return BytesIO(json.dumps({'data': [{'index': i, 'embedding': v} for i, v in vectors],
                                   **extra}).encode())

    def test_response_order_normalization_and_request(self):
        response = self.response([(1, [0, 3]), (0, [4, 0])], usage={'prompt_tokens': 9, 'cost_rial': 1})
        with patch.object(self.client.opener, 'open', return_value=response) as request:
            self.assertEqual(self.client.embed(['first', 'second']), [[1.0, 0.0], [0.0, 1.0]])
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload['input'], ['first', 'second'])
        self.assertEqual(payload['model'], self.client.config.model)
        self.assertEqual(self.client.tokens, 9)
        self.assertEqual(self.client.cost_rial, 1)

    def test_query_instruction_used_only_for_query(self):
        with patch.object(self.client, 'embed', return_value=[[1, 0]]) as call:
            self.client.query('test question')
        self.assertTrue(call.call_args.args[0][0].startswith('Instruct: '))
        self.assertIn('\nQuery: test question', call.call_args.args[0][0])

    def test_unauthorized_not_retried_or_key_exposed(self):
        error = HTTPError('https://example.test', 401, 'Unauthorized', {}, BytesIO(b'private body'))
        with patch.object(self.client.opener, 'open', side_effect=error) as request:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as caught:
                self.client.embed(['hello'])
        self.assertEqual(request.call_count, 1)
        self.assertNotIn(self.client.api_key, str(caught.exception))
        self.assertNotIn('private body', str(caught.exception))

    def test_rate_limit_retried(self):
        error = HTTPError('https://example.test', 429, 'Limited', {'Retry-After': '1'}, BytesIO())
        with patch.object(self.client.opener, 'open', side_effect=[error, self.response([(0, [1, 0])])]) as request:
            self.assertEqual(self.client.embed(['hello']), [[1.0, 0.0]])
        self.assertEqual(request.call_count, 2)

    def test_transport_retries_bounded(self):
        with patch.object(self.client.opener, 'open', side_effect=URLError('network unavailable')) as request:
            with self.assertRaisesRegex(RuntimeError, 'after retries'):
                self.client.embed(['hello'])
        self.assertEqual(request.call_count, 4)

    def test_invalid_vectors_and_duplicate_indices_rejected(self):
        for vectors in ([(0, [1])], [(0, [0, 0])], [(0, [float('nan'), 1])], [(0, [True, 1])]):
            with self.subTest(vectors=vectors):
                with patch.object(self.client.opener, 'open', return_value=self.response(vectors)):
                    with self.assertRaises(ValueError):
                        self.client.embed(['hello'])
        with patch.object(self.client.opener, 'open', return_value=self.response([(0, [1, 0]), (0, [1, 0])])):
            with self.assertRaisesRegex(ValueError, 'indices'):
                self.client.embed(['one', 'two'])

    def test_unicode_normalization(self):
        self.assertEqual(tokenize('حساب كلي ١٠١٠٢'), tokenize('حساب کلی ۱۰۱۰۲'))


if __name__ == '__main__':
    unittest.main()
