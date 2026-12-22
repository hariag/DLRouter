"""Fresh synthetic controls, no changes to existing services or data."""

import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from transformers import AutoTokenizer


PREFILL = (16756, 16766)
DECODE, ROUTER = 16758, 16760
MODEL = 'dot-combined'
OUT = Path('/out')
tok = AutoTokenizer.from_pretrained('/models/qwen', local_files_only=True)


def read(port, path, obj=None):
    req = Request(
        f'http://127.0.0.1:{port}' + path,
        None if obj is None else json.dumps(obj).encode(),
        {'Content-Type': 'application/json'},
    )
    try:
        with urlopen(req, timeout=52) as resp:
            return resp.status, resp.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def complete(port, tokens, count=8, status=200):
    code, body = read(
        port,
        '/v1/completions',
        dict(
            model=MODEL,
            prompt=tokens,
            temperature=0,
            max_tokens=count,
            return_token_ids=True,
        ),
    )
    assert code == status, (port, code, body[:450])
    return json.loads(body)


def signature(result):
    c = result['choices'][0]
    return c['token_ids'], c['text'], c['finish_reason'], result['usage']['prompt_tokens']


def metrics():
    status, body = read(DECODE, '/metrics')
    assert status == 200
    results = {}
    for line in body.decode().splitlines():
        if not line or line.startswith('#'):
            continue
        if any(
            mark in line
            for mark in (
                'nixl_bytes_transferred_sum',
                'nixl_num_failed_transfers_total',
                'source="external_kv_transfer"',
            )
        ):
            key, value = line.rsplit(maxsplit=1)
            results[key] = float(value)
    return results


def until(pred, seconds=18):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = pred()
        if value:
            return value
        time.sleep(0.12)
    raise AssertionError('timed out waiting for expected observation')


def verify():
    plan = []
    for num, tag in enumerate(('miss', 'caseA', 'caseB', 'postcancel')):
        text = (f'Cold fixture {tag} Synthetic public fixture for model cache behavior. ') * 60
        text += '\nQuestion: 2+2? Answer:'
        tokens = tok.encode(text, add_special_tokens=False)
        plan.append(dict(tag=tag, tokens=tokens, bad_receipt=num == 3))
    (OUT / 'fixtures.json').write_text(json.dumps(plan))
    until(lambda: read(ROUTER, '/v1/models')[0] == 200)
    for fixture, prefill in zip(plan, (None, 0, 1, 0)):
        tag = fixture['tag']
        tokens = fixture['tokens']
        control = signature(complete(DECODE, tokens))
        if prefill is not None:
            log = OUT / f'lmcache-{prefill}.log'
            offset = len(log.read_bytes())
            complete(PREFILL[prefill], tokens, 1)
            until(lambda: b'Stored 512 of 512' in log.read_bytes()[offset:])
        before = metrics()
        expected_status = 502 if fixture['bad_receipt'] else 200
        route = complete(ROUTER, tokens, status=expected_status)
        if expected_status == 200:
            assert signature(route) == control
        if prefill is None or fixture['bad_receipt']:
            assert metrics() == before, (tag, 'unexpected external KV consumption')
            assert signature(complete(DECODE, tokens)) == control
        else:

            def observed():
                delta = {k: v - before.get(k, 0) for k, v in metrics().items()}
                assert all(v == 0 for k, v in delta.items() if 'failed' in k), delta
                return (
                    delta
                    if (
                        any(v > 0 and 'bytes' in k for k, v in delta.items())
                        and any(v == len(tokens) and 'external_kv_transfer' in k for k, v in delta.items())
                    )
                    else None
                )

            summary = until(observed)
            print(f'DECODE_EXTERNAL_VERIFIED {tag} P={prefill} prompt={len(tokens)} {summary}', flush=True)
        print(f'CONTROL {tag} status={expected_status} output_match={expected_status == 200}', flush=True)


verify()
