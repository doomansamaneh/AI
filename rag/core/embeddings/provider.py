"""Hibana Qwen embedding client. No third-party Python packages required."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

from .credentials import get_api_key


QUERY_INSTRUCTION = 'Given a question, retrieve relevant help passages that answer the question.'


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Config:
    model: str = 'qwen/qwen3-embedding-8b'
    base_url: str = 'https://api-ai.hibanacloud.ir/v1'
    dimensions: int = 4096
    revision: str = '1'
    max_input_bytes: int = 24000

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (url.scheme != 'https' or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError('Embedding URL must be HTTPS without credentials/query/fragment.')
        if not self.model.strip() or not self.revision.strip():
            raise ValueError('Model and revision are required.')
        if self.dimensions < 1 or self.max_input_bytes < 1:
            raise ValueError('Dimensions and byte limit must be positive.')

    @property
    def identity(self):
        profile = asdict(self)
        profile['base_url'] = self.base_url.rstrip('/')
        profile['query_instruction'] = QUERY_INSTRUCTION
        profile['pipeline_version'] = 1
        return sha(json.dumps(profile, sort_keys=True).encode())


def unit_vector(vector, dimensions):
    if not isinstance(vector, list) or len(vector) != dimensions:
        raise ValueError('Embedding dimensions mismatch.')
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
        raise ValueError('Embedding contains invalid numeric values.')
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError('Embedding has invalid magnitude.')
    return [x / norm for x in vector]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError('Embedding service redirected; verify its configured URL.')


class Client:
    def __init__(self, config, api_key=None, timeout=60, retries=3):
        if api_key is None:
            api_key = get_api_key()
        if not api_key or any(c.isspace() for c in api_key):
            raise ValueError('A complete API key without whitespace is required.')
        self.config, self.api_key = config, api_key
        self.timeout, self.retries = timeout, retries
        self.opener = build_opener(NoRedirect())
        self.next_request = 0
        self.tokens = 0
        self.cost_rial = 0

    def embed(self, texts):
        if not 1 <= len(texts) <= 16:
            raise ValueError('Batch must contain 1 to 16 texts.')
        if any(not t.strip() or len(t.encode('utf-8')) > self.config.max_input_bytes for t in texts):
            raise ValueError('Empty or oversized embedding input; revise the chunk instead of truncating it.')
        payload = {'model': self.config.model, 'input': texts, 'encoding_format': 'float'}
        request = Request(self.config.base_url.rstrip('/') + '/embeddings',
                          data=json.dumps(payload).encode('utf-8'), method='POST',
                          headers={'Authorization': 'Bearer ' + self.api_key,
                                   'Content-Type': 'application/json'})
        for attempt in range(self.retries + 1):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 1.3
            delay = min(2 ** attempt, 20)
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    result = json.load(response)
                break
            except HTTPError as error:
                status = error.code
                retry_after = error.headers.get('Retry-After', '') if error.headers else ''
                error.close()
                if status not in (408, 429, 500, 502, 503, 504) or attempt == self.retries:
                    raise RuntimeError(f'Embedding HTTP {status}; check key, credit, permissions or service status.') from None
                if retry_after.isdigit():
                    delay = min(max(delay, int(retry_after)), 30)
            except (URLError, TimeoutError, OSError):
                if attempt == self.retries:
                    raise RuntimeError('Embedding connection failed after retries.') from None
            time.sleep(delay)
        rows = result.get('data') if isinstance(result, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ValueError('Invalid embedding response count.')
        ordered = [None] * len(texts)
        for row in rows:
            index = row.get('index') if isinstance(row, dict) else None
            if type(index) is not int or not 0 <= index < len(texts) or ordered[index] is not None:
                raise ValueError('Invalid embedding response indices.')
            ordered[index] = unit_vector(row.get('embedding'), self.config.dimensions)
        usage = result.get('usage', {})
        if isinstance(usage, dict):
            for name, attr in [('prompt_tokens', 'tokens'), ('cost_rial', 'cost_rial')]:
                value = usage.get(name, 0)
                if type(value) in (float, int) and math.isfinite(value) and value >= 0:
                    setattr(self, attr, getattr(self, attr) + value)
        return ordered

    def query(self, text):
        return self.embed([f'Instruct: {QUERY_INSTRUCTION}\nQuery: {text}'])[0]
