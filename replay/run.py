"""Replay a fixed workload against a user-started loopback chat endpoint."""
import argparse
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import ipaddress
import json
from pathlib import Path
import re
import sys
from threading import TIMEOUT_MAX
from time import perf_counter

from workload import load_workload

FIXED = 'Acknowledged. (fixed reply for prompt-identity across arms)'
SAMPLING = {'temperature': 0, 'top_p': 1, 'seed': 0}
CHAT_PATH = '/v1/chat/completions'
MAX_REPLY_BYTES = 1024 * 1024


class ReplayFailure(Exception):
    """A diagnostic safe to record; never include server-supplied strings."""


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')


def histories(turns):
    messages = []
    for turn in turns:
        messages.append({'role': 'user', 'content': turn['text']})
        yield messages.copy()
        messages.append({'role': 'assistant', 'content': FIXED})


def post(address, body, timeout):
    with closing(HTTPConnection(*address, timeout=timeout)) as conn:
        conn.request('POST', CHAT_PATH, body, {'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ReplayFailure(f'HTTP {response.status}')
            data = response.read(MAX_REPLY_BYTES + 1)
            if len(data) > MAX_REPLY_BYTES or response.length not in (None, 0):
                raise ValueError('oversized or truncated response')
            return json.loads(data)


def count(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError('invalid token count')
    return value


def telemetry(usage):
    details = usage.get('prompt_tokens_details')
    cached = None if details is None else count(details.get('cached_tokens'))
    return dict(prompt_tokens=count(usage.get('prompt_tokens')), completion_tokens=count(usage.get('completion_tokens')),
                cached_tokens=cached, cache='unknown' if cached is None else ('hit' if cached else 'miss'))


def score(row, content, expected):
    if row['seed']:
        stopped_with_output = row['finish'] == 'stop' and any((row['completion_tokens'], content, row['reasoning_chars']))
        if row['finish'] != 'length' and not stopped_with_output:
            raise ReplayFailure('invalid prefix seed')
        return
    if row['finish'] != 'stop' or not content.strip():
        raise ReplayFailure('incomplete answer')
    if expected is not None:
        if content.strip().casefold() != expected.strip().casefold():
            raise ReplayFailure('incorrect answer')
        row['answer_pass'] = True


def message_text(message):
    content, reasoning = message.get('content'), message.get('reasoning_content')
    if any(value is not None and not isinstance(value, str) for value in (content, reasoning)):
        raise ValueError('invalid message text')
    if message.get('role', 'assistant') != 'assistant' or 'content' not in message and reasoning is None:
        raise ValueError('invalid assistant message')
    return content or '', reasoning or ''


def read_reply(reply, row, expected):
    if reply.get('error') is not None:
        raise ReplayFailure('server reported an error')
    choice, = reply['choices']
    content, reasoning = message_text(choice['message'])
    finish = choice['finish_reason']
    row.update(finish=finish if finish in ('length', 'stop', 'content_filter', 'tool_calls', 'function_call') else 'other',
               content_chars=len(content), reasoning_chars=len(reasoning))
    usage = reply.get('usage')
    if usage is not None:
        row.update(telemetry(usage))
        tokens = row['completion_tokens']
        if tokens is not None and not 1 <= tokens <= row['max_tokens']:
            raise ReplayFailure('completion count outside token budget')
    score(row, content, expected)


def measure(address, body, turn, timeout):
    row: dict = dict(turn=turn['turn'], seed=turn['seed'], max_tokens=turn['max_tokens'], payload_sha256=sha256(body).hexdigest(),
               answer_pass=None if turn['seed'] or turn['expected'] is None else False, error=None,
               finish=None, content_chars=None, reasoning_chars=None, **telemetry({}))
    start = perf_counter()
    try:
        reply = post(address, body, timeout)
        read_reply(reply, row, turn['expected'])
    except ReplayFailure as exc:
        row['error'] = str(exc)
    except TimeoutError:
        row['error'] = 'timeout'
    except OSError:
        row['error'] = 'connection error'
    except (HTTPException, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        row['error'] = 'invalid response'
    row['elapsed_s'] = perf_counter() - start
    return row


def replay(args, address):
    turns = load_workload(args.workload)
    prompts = list(histories(turns))
    record = dict(model=args.model, workload=args.workload, sampling=SAMPLING, timeout_s=args.timeout,
                  prompt_sha256=sha256(encoded(prompts)).hexdigest(), workload_sha256=sha256(encoded(turns)).hexdigest(),
                  turns=[turn['turn'] for turn in turns])
    args.out.mkdir()
    with (args.out / 'run.json').open('x', encoding='utf-8') as stream:
        print(json.dumps(record, indent=2), file=stream)
    with (args.out / 'turns.jsonl').open('x', encoding='utf-8') as stream:
        for turn, messages in zip(turns, prompts):
            body = encoded(dict(model=args.model, messages=messages, max_tokens=turn['max_tokens'], stream=False, **SAMPLING))
            row = measure(address, body, turn, args.timeout)
            print(json.dumps(row), file=stream, flush=True)
            if row['error']:
                print(f"{row['turn']}: {row['error']}", file=sys.stderr)
                return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', required=True, metavar='ORIGIN')
    parser.add_argument('--model', required=True)
    parser.add_argument('--workload', choices=['smoke', 'deep'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=2400, metavar='SECONDS', help='socket I/O timeout (default: 2400 seconds)')
    args = parser.parse_args()
    if not args.model.strip():
        parser.error('model ID cannot be blank')
    if not 0 < args.timeout <= TIMEOUT_MAX:
        parser.error('timeout must be a positive number within the platform limit')
    try:
        address = endpoint(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        return replay(args, address)
    except FileExistsError:
        print('output already exists; use a new directory', file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f'cannot read workload or write run: {type(exc).__name__}', file=sys.stderr)
    return 1


def endpoint(origin):
    match = re.fullmatch(r'http://(?:\[([0-9a-fA-F:]+)\]|([0-9.]+))(?::([0-9]{1,5}))?/?', origin)
    if not match:
        raise ValueError('expected http://numeric-loopback[:port]')
    host = ipaddress.ip_address(match[1] or match[2])
    port = int(match[3] or 80)
    if not host.is_loopback or not 1 <= port <= 65535:
        raise ValueError('expected a loopback address and valid port')
    return str(host), port


if __name__ == '__main__':
    sys.exit(main())
