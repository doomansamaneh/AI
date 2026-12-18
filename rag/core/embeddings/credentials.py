"""Current-user Windows DPAPI key storage; plaintext is never written to disk.

Server-side callers can reuse get_api_key() at startup. On Linux, supply
HIBANA_API_KEY through the service environment or a secret manager instead.
"""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


SECRET_PATH = Path(__file__).resolve().parent / '.secrets' / 'hibana_api_key.dpapi'
MAGIC = b'RAG-HIBANA-DPAPI\x00\x01'


def validate_key(key):
    if (not isinstance(key, str) or not key or len(key) > 8192
            or any(not 33 <= ord(char) <= 126 for char in key)):
        raise ValueError('Enter the complete API key using printable ASCII without spaces.')
    return key


def _windows():
    if os.name != 'nt':
        raise RuntimeError('DPAPI storage needs Windows. On a VPS, configure HIBANA_API_KEY in the service environment.')


def _dpapi(data, decrypt=False):
    _windows()

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    crypto = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    name = 'CryptUnprotectData' if decrypt else 'CryptProtectData'
    operation = getattr(crypto, name)
    operation.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p if decrypt else wintypes.LPCWSTR,
                          ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                          wintypes.DWORD, ctypes.POINTER(Blob)]
    operation.restype = wintypes.BOOL
    buffer = ctypes.create_string_buffer(data, len(data))
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    result = Blob()
    try:
        # UI_FORBIDDEN only: deliberately do not use LOCAL_MACHINE scope.
        if not operation(ctypes.byref(source), None if decrypt else 'RAG Hibana API key',
                         None, None, None, 1, ctypes.byref(result)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.memset(buffer, 0, len(data))
        if result.data:
            ctypes.memset(result.data, 0, result.size)
            kernel.LocalFree(result.data)


def _restrict_access(path):
    """Set a protected DACL granting only current account and SYSTEM full access."""
    _windows()
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    pointer = ctypes.c_void_p
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    security.OpenProcessToken.restype = wintypes.BOOL
    security.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, pointer,
                                              wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    security.GetTokenInformation.restype = wintypes.BOOL
    security.ConvertSidToStringSidW.argtypes = [pointer, ctypes.POINTER(pointer)]
    security.ConvertSidToStringSidW.restype = wintypes.BOOL
    security.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(pointer), ctypes.POINTER(wintypes.DWORD)]
    security.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    security.GetSecurityDescriptorDacl.argtypes = [pointer, ctypes.POINTER(wintypes.BOOL),
                                                  ctypes.POINTER(pointer), ctypes.POINTER(wintypes.BOOL)]
    security.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    security.SetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
                                              pointer, pointer, pointer, pointer]
    security.SetNamedSecurityInfoW.restype = wintypes.DWORD
    security.GetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
                                              pointer, pointer, pointer, pointer, ctypes.POINTER(pointer)]
    security.GetNamedSecurityInfoW.restype = wintypes.DWORD
    security.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        pointer, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(pointer), pointer]
    security.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL

    def as_sddl(descriptor):
        text = pointer()
        try:
            if not security.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                    descriptor, 1, 4, ctypes.byref(text), None):
                raise ctypes.WinError(ctypes.get_last_error())
            return ctypes.wstring_at(text)
        finally:
            if text:
                kernel.LocalFree(text)

    class SidAndAttributes(ctypes.Structure):
        _fields_ = [('sid', pointer), ('attributes', wintypes.DWORD)]

    token = wintypes.HANDLE()
    sid_string, descriptor, actual = pointer(), pointer(), pointer()
    try:
        if not security.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
            raise ctypes.WinError(ctypes.get_last_error())
        size = wintypes.DWORD()
        security.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        if not size.value:
            raise ctypes.WinError(ctypes.get_last_error())
        buffer = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 1, buffer, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        sid = ctypes.cast(buffer, ctypes.POINTER(SidAndAttributes)).contents.sid
        if not security.ConvertSidToStringSidW(sid, ctypes.byref(sid_string)):
            raise ctypes.WinError(ctypes.get_last_error())
        user = ctypes.wstring_at(sid_string)
        inherit = 'OICI' if path.is_dir() else ''
        sddl = f'D:P(A;{inherit};FA;;;{user})(A;{inherit};FA;;;SY)'
        if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None):
            raise ctypes.WinError(ctypes.get_last_error())
        present, defaulted, dacl = wintypes.BOOL(), wintypes.BOOL(), pointer()
        if not security.GetSecurityDescriptorDacl(descriptor, ctypes.byref(present),
                                                  ctypes.byref(dacl), ctypes.byref(defaulted)) or not present:
            raise RuntimeError('Cannot construct private key permissions.')
        error = security.SetNamedSecurityInfoW(str(path), 1, 0x80000004, None, None, dacl, None)
        if error:
            raise ctypes.WinError(error)
        error = security.GetNamedSecurityInfoW(str(path), 1, 4, None, None, None, None, ctypes.byref(actual))
        if error:
            raise ctypes.WinError(error)
        if not _permissions_match(as_sddl(actual), as_sddl(descriptor)):
            raise RuntimeError('Windows did not apply private key permissions. Run save-key in a regular Windows terminal; previous key was not replaced.')
    finally:
        if actual:
            kernel.LocalFree(actual)
        if descriptor:
            kernel.LocalFree(descriptor)
        if sid_string:
            kernel.LocalFree(sid_string)
        if token:
            kernel.CloseHandle(token)


def _permissions_match(actual, expected):
    """Verify native readback, including protection from parent ACL inheritance."""
    return ('P' in actual.split('(', 1)[0]
            and sorted(re.findall(r'\([^()]*\)', actual)) == sorted(re.findall(r'\([^()]*\)', expected)))


def save_key(key, path=None):
    """Encrypt first; atomically replace only after encryption and ACL setup succeed."""
    _windows()
    key = validate_key(key)
    path = Path(path) if path is not None else SECRET_PATH
    encrypted = MAGIC + _dpapi(key.encode('ascii'))
    if path.parent.is_symlink() or getattr(path.parent, 'is_junction', lambda: False)():
        raise ValueError('Key directory must be a regular local directory.')
    path.parent.mkdir(parents=True, exist_ok=True)
    _restrict_access(path.parent)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix='.dpapi.tmp') as handle:
            temporary = Path(handle.name)
            handle.write(encrypted)
            handle.flush()
            os.fsync(handle.fileno())
        _restrict_access(temporary)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_saved_key(path=None):
    path = Path(path) if path is not None else SECRET_PATH
    if not path.exists():
        return None
    _windows()
    try:
        if path.stat().st_size > 65536:
            raise ValueError('Invalid encrypted key file.')
        raw = path.read_bytes()
        if not raw.startswith(MAGIC) or len(raw) <= len(MAGIC):
            raise ValueError('Invalid encrypted key file.')
        return validate_key(_dpapi(raw[len(MAGIC):], decrypt=True).decode('ascii'))
    except (OSError, ValueError):
        raise RuntimeError('Saved key cannot be decrypted. Use save-key on this Windows account/computer to replace it.') from None


def get_api_key():
    """Noninteractive: environment first, then current-user DPAPI; never log key."""
    environment = os.getenv('HIBANA_API_KEY', '').strip()
    if environment:
        return validate_key(environment)
    saved = load_saved_key()
    if saved is not None:
        return saved
    raise RuntimeError('No API key configured. Run python -B -m core.embeddings save-key --ask-key once.')
