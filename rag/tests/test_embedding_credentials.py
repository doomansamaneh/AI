"""Credential handling tests; real DPAPI uses disposable fake keys, never the API."""
from contextlib import redirect_stdout
from io import StringIO
import csv
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.embeddings import credentials
from core.embeddings.provider import Client, Config
import core.embeddings.__main__ as cli


def in_app_container():
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    security.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                            wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    token, flag, size = wintypes.HANDLE(), wintypes.DWORD(), wintypes.DWORD()
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not security.GetTokenInformation(token, 29, ctypes.byref(flag), 4, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return bool(flag.value)
    finally:
        kernel.CloseHandle(token)


class CredentialSelectionTests(unittest.TestCase):
    def test_permission_readback_requires_protection_and_no_extra_accounts(self):
        expected = 'D:P(A;;FA;;;SY)(A;;FA;;;S-1-5-21-1)'
        self.assertTrue(credentials._permissions_match('D:PAI(A;;FA;;;S-1-5-21-1)(A;;FA;;;SY)', expected))
        self.assertFalse(credentials._permissions_match(expected.replace('D:P', 'D:'), expected))
        self.assertFalse(credentials._permissions_match(expected+'(A;;FA;;;WD)', expected))

    def test_environment_key_needs_no_dpapi_or_prompt(self):
        with patch.dict(os.environ, {'HIBANA_API_KEY': 'offline-env-key'}, clear=True):
            with patch.object(credentials, 'load_saved_key') as saved:
                self.assertEqual(credentials.get_api_key(), 'offline-env-key')
                saved.assert_not_called()

    def test_saved_key_used_without_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(credentials, 'load_saved_key', return_value='offline-saved-key') as saved:
                self.assertEqual(credentials.get_api_key(), 'offline-saved-key')
                self.assertEqual(credentials.get_api_key(), 'offline-saved-key')
                self.assertEqual(saved.call_count, 2)

    def test_no_key_gives_actionable_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(credentials, 'load_saved_key', return_value=None):
                with self.assertRaisesRegex(RuntimeError, 'save-key'):
                    credentials.get_api_key()

    def test_client_resolves_key_once_at_construction(self):
        with patch('core.embeddings.provider.get_api_key', return_value='offline-automatic-key') as resolve:
            client = Client(Config())
            self.assertEqual(client.api_key, 'offline-automatic-key')
            resolve.assert_called_once_with()

    def test_invalid_key_rejected_without_printing_value(self):
        for value in ('', 'bad key', 'bad\nkey', '\u0643', 'x'*8193):
            with self.subTest(length=len(value)):
                with self.assertRaises(ValueError):
                    credentials.validate_key(value)

    def test_save_command_never_calls_api(self):
        log = StringIO()
        with patch('builtins.input', return_value='offline-key'):
            with patch.object(cli, 'save_key') as save, patch.object(cli, 'Client') as client:
                with redirect_stdout(log):
                    self.assertEqual(cli.main(['save-key', '--ask-key']), 0)
        save.assert_called_once_with('offline-key')
        client.assert_not_called()
        self.assertNotIn('offline-key', log.getvalue())

    def test_menu_saves_missing_key_once_then_passes_query_without_shell(self):
        query = 'a question & literal command characters'
        with patch.object(cli, 'load_env'), patch.object(cli, 'get_api_key', side_effect=RuntimeError('No key')):
            with patch('builtins.input', side_effect=['3', query, '0']):
                with patch.object(cli, 'main', return_value=0) as call:
                    with redirect_stdout(StringIO()):
                        self.assertEqual(cli.launch(), 0)
        self.assertEqual(call.call_args_list[0].args[0], ['save-key', '--ask-key'])
        self.assertEqual(call.call_args_list[1].args[0], ['search', '--query', query])


@unittest.skipUnless(os.name == 'nt', 'Native Windows DPAPI/ACL tests')
class WindowsStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='rag_key_test_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'private'/'test.dpapi'
        self.key = 'offline-fake-key-not-a-live-credential'
        self.restrict_access = credentials._restrict_access
        self.app_container = in_app_container()
        if self.app_container:
            # The host filesystem virtualizes ACL writes. Keep DPAPI tests native,
            # isolate ACL setup there, and explicitly skip only its positive test.
            acl = patch.object(credentials, '_restrict_access')
            acl.start()
            self.addCleanup(acl.stop)

    def test_unverified_permissions_never_replace_existing_key(self):
        credentials.save_key(self.key, self.path)
        before = self.path.read_bytes()
        with patch.object(credentials, '_restrict_access', self.restrict_access):
            with patch.object(credentials, '_permissions_match', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'regular Windows terminal'):
                    credentials.save_key('offline-replacement-key', self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_native_round_trip_tamper_and_replacement(self):
        credentials.save_key(self.key, self.path)
        raw = self.path.read_bytes()
        self.assertNotIn(self.key.encode(), raw)
        self.assertTrue(raw.startswith(credentials.MAGIC))
        self.assertEqual(credentials.load_saved_key(self.path), self.key)
        self.path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(RuntimeError, 'cannot be decrypted'):
            credentials.load_saved_key(self.path)
        credentials.save_key('offline-replacement-key', self.path)
        self.assertEqual(credentials.load_saved_key(self.path), 'offline-replacement-key')
        self.assertEqual(len(list(self.path.parent.iterdir())), 1)

    def test_failed_encryption_preserves_previous_key(self):
        credentials.save_key(self.key, self.path)
        before = self.path.read_bytes()
        with patch.object(credentials, '_dpapi', side_effect=OSError('Simulated DPAPI failure')):
            with self.assertRaises(OSError):
                credentials.save_key('offline-replacement-key', self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_temporary_file_permissions_preserves_previous_key(self):
        credentials.save_key(self.key, self.path)
        before = self.path.read_bytes()
        restrict = credentials._restrict_access

        def fail_for_file(path):
            if not path.is_dir():
                raise OSError('Simulated ACL failure')
            restrict(path)

        with patch.object(credentials, '_restrict_access', side_effect=fail_for_file):
            with self.assertRaises(OSError):
                credentials.save_key('offline-replacement-key', self.path)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(list(self.path.parent.iterdir())), 1)

    def test_private_dacl_has_only_current_account_and_system(self):
        if self.app_container:
            self.skipTest('Host AppContainer virtualizes ACLs; positive enforcement needs a regular Windows terminal.')
        credentials.save_key(self.key, self.path)
        security = ctypes.WinDLL('advapi32', use_last_error=True)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        pointer = ctypes.c_void_p
        kernel.LocalFree.argtypes = [pointer]
        kernel.LocalFree.restype = pointer
        security.GetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
                                                   pointer, pointer, pointer, pointer, ctypes.POINTER(pointer)]
        security.GetNamedSecurityInfoW.restype = wintypes.DWORD
        security.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
            pointer, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(pointer), pointer]
        security.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
        descriptor, text = pointer(), pointer()
        try:
            self.assertEqual(security.GetNamedSecurityInfoW(str(self.path), 1, 4,
                                                            None, None, None, None, ctypes.byref(descriptor)), 0)
            self.assertTrue(security.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor, 1, 4, ctypes.byref(text), None))
            sddl = ctypes.wstring_at(text)
        finally:
            if text:
                kernel.LocalFree(text)
            if descriptor:
                kernel.LocalFree(descriptor)
        identity = subprocess.run(['whoami.exe', '/user', '/fo', 'csv', '/nh'],
                                  capture_output=True, text=True, timeout=30, check=True)
        user_sid = next(csv.reader(identity.stdout.strip().splitlines()))[1]
        rules = [ace.split(';') for ace in re.findall(r'\(([^()]*)\)', sddl)]
        self.assertIn('P', sddl.split('(', 1)[0])
        self.assertEqual(len(rules), 2)
        self.assertEqual({rule[5] for rule in rules}, {user_sid, 'SY'})
        self.assertTrue(all(rule[0] == 'A' and 'ID' not in rule[1] and rule[2] == 'FA' for rule in rules))

    def test_batch_launcher_works_from_a_different_directory(self):
        batch = Path(__file__).resolve().parents[1]/'core/embeddings/run.bat'
        result = subprocess.run(['cmd.exe', '/d', '/c', str(batch)], input='0\n\n',
                                cwd=self.temp.name, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Landa embedding and Hybrid search', result.stdout)


if __name__ == '__main__':
    unittest.main()
