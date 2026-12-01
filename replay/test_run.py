import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from workload import load_workload

HERE = Path(__file__).resolve().parent


def response(content, finish='stop', **fields):
    return {'choices': [{'message': {'role': 'assistant', 'content': content},
                         'finish_reason': finish}], **fields}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'run'
        self.pending = []
        self.received = []
        pending, received = self.pending, self.received

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, self.rfile.read(int(self.headers['Content-Length']))))
                status, body, headers = pending.pop(0)
                if body is None:
                    time.sleep(0.25)
                    return
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = self.enterContext(ThreadingHTTPServer(('127.0.0.1', 0), Handler))
        worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.origin = f'http://127.0.0.1:{server.server_port}'

    def queue(self, data):
        self.pending.append((200, json.dumps(data).encode(), {}))

    def cli(self, model='test', workload='smoke', timeout='5'):
        return subprocess.run([sys.executable, '-B', str(HERE / 'run.py'), '--endpoint', self.origin,
                               '--model', model, '--workload', workload, '--out', str(self.out),
                               '--timeout', timeout], capture_output=True, text=True, timeout=10,
                              env={**os.environ, 'http_proxy': 'http://127.0.0.1:1', 'no_proxy': ''})

    def rows(self):
        return [json.loads(line) for line in (self.out / 'turns.jsonl').read_text().splitlines()]

    def test_smoke_cli_records_actual_requests_and_fixed_history(self):
        seed, scored = load_workload('smoke')
        expected = scored['expected']
        assert isinstance(expected, str)
        answer = '  ' + expected.upper() + '\n'
        fingerprints = []
        for model in ('model-a', 'model-b'):
            self.out = self.out.with_name(model)
            self.queue(response('SECRET ' + model, 'length'))
            self.queue(response(answer, usage={'prompt_tokens': 23, 'completion_tokens': 4,
                                               'prompt_tokens_details': {'cached_tokens': 18}}))
            result = self.cli(model)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.out / 'run.json').exists(), 'missing run record')
            record = json.loads((self.out / 'run.json').read_text())
            self.assertEqual((record['model'], record['workload']), (model, 'smoke'))
            rows = self.rows()
            self.assertEqual([r['answer_pass'] for r in rows], [None, True])
            self.assertEqual(rows[0]['cache'], 'unknown')
            self.assertIsNone(rows[0]['completion_tokens'])
            self.assertEqual(rows[1]['cached_tokens'], 18)
            self.assertEqual((rows[1]['content_chars'], rows[1]['reasoning_chars']), (len(answer), 0))
            self.assertEqual((rows[1]['prompt_tokens'], rows[1]['completion_tokens']), (23, 4))
            prompts = []
            for row, (path, body), turn in zip(rows, self.received[-2:], [seed, scored]):
                self.assertEqual(path, '/v1/chat/completions')
                self.assertEqual(row['payload_sha256'], hashlib.sha256(body).hexdigest())
                self.assertGreater(row['elapsed_s'], 0)
                payload = json.loads(body)
                prompts.append(payload['messages'])
                self.assertEqual(payload['max_tokens'], turn['max_tokens'])
                self.assertEqual(payload['messages'][-1], {'role': 'user', 'content': turn['text']})
                self.assertEqual(payload['model'], model)
                self.assertFalse(payload['stream'])
                for key in ('temperature', 'top_p', 'seed'):
                    self.assertEqual(payload[key], record['sampling'][key])
                self.assertEqual(payload['temperature'], 0)
            self.assertEqual([m['role'] for m in prompts[-1]], ['user', 'assistant', 'user'])
            self.assertNotIn('SECRET', str(prompts) + str(rows) + str(record))
            self.assertNotIn(seed['text'], str(record) + str(rows))
            canonical = json.dumps(prompts, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
            self.assertEqual(record['prompt_sha256'], hashlib.sha256(canonical).hexdigest())
            fingerprints.append(record['prompt_sha256'])
        self.assertEqual(fingerprints[0], fingerprints[1])

    def test_only_complete_exact_answers_pass(self):
        expected = load_workload('smoke')[1]['expected']
        assert isinstance(expected, str)
        cases = [response('the key is ' + expected), response(expected, 'length'),
                 response('  '), response(expected, usage={'completion_tokens': 0}),
                 response(expected, usage={'completion_tokens': 99999}),
                 response(expected, error={'message': 'private thinking'})]
        cases[2]['choices'][0]['message']['reasoning_content'] = 'private thinking'
        for i, invalid in enumerate(cases):
            with self.subTest(case=i):
                self.out = self.out.with_name(f'score-{i}')
                self.queue(response(None, 'length', usage={'completion_tokens': 1}))
                self.queue(invalid)
                result = self.cli()
                self.assertEqual(result.returncode, 1, result.stderr)
                row = self.rows()[-1]
                self.assertIs(row['answer_pass'], False)
                self.assertTrue(row['error'])
                self.assertNotIn('private thinking', str(row) + result.stderr)
                if i == 2:
                    self.assertEqual(row['reasoning_chars'], len('private thinking'))

    def test_incomplete_deep_turn_stops_without_requesting_next_turn(self):
        self.queue(response(None, 'length'))
        self.queue(response('truncated', 'length'))
        self.queue(response('never asked'))
        result = self.cli(workload='deep')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual([r['turn'] for r in self.rows()], ['turn1', 'turn2'])
        self.assertIsNone(self.rows()[-1]['answer_pass'])
        self.assertEqual(len(self.received), 2)

    def test_transport_and_protocol_errors_are_recorded_without_private_data(self):
        valid = json.dumps(response('private-data', 'length')).encode()
        cases = [(503, b'private-data', {}, 'HTTP 503'),
                 (307, valid, {'Location': self.origin + '/elsewhere'}, 'HTTP 307'),
                 (200, None, {}, 'timeout'),
                 (200, valid, {'Content-Length': str(len(valid) + 20)}, 'invalid response'),
                 (200, b'private-data', {}, 'invalid response'),
                 (200, b'{"choices": []}', {}, 'invalid response'),
                 (200, b'{"choices":[{"finish_reason":"length"}]}', {}, 'invalid response')]
        for i, (status, body, headers, error) in enumerate(cases):
            with self.subTest(case=i):
                self.out = self.out.with_name(f'failure-{i}')
                self.pending.append((status, body, headers))
                result = self.cli(timeout='0.05' if body is None else '5')
                self.assertEqual(result.returncode, 1)
                self.assertNotIn('Traceback', result.stderr)
                row, = self.rows()
                self.assertEqual(row['error'], error)
                self.assertIsNone(row['answer_pass'])
                self.assertEqual(row['payload_sha256'], hashlib.sha256(self.received[-1][1]).hexdigest())
                self.assertNotIn('private-data', str(row) + result.stderr + result.stdout)
                self.assertGreater(row['elapsed_s'], 0)
        self.assertEqual(len(self.received), len(cases))

    def test_invalid_seed_and_malformed_telemetry_fail_closed(self):
        for i, bad in enumerate([response(None, 'length', usage={'completion_tokens': 0}), response(None, 'stop'),
                                 response('wrong', 'private-data'),
                                 response({'private-data': 'text'}, 'length'),
                                 response('x', 'length', usage={'prompt_tokens': 'private-data'})]):
            with self.subTest(case=i):
                self.out = self.out.with_name(f'bad-seed-{i}')
                self.queue(bad)
                result = self.cli()
                self.assertEqual(result.returncode, 1)
                row, = self.rows()
                self.assertTrue(row['error'])
                self.assertNotIn('private-data', str(row) + result.stderr)

    def test_never_clobbers_an_existing_output_directory(self):
        self.out.mkdir()
        old = self.out / 'turns.jsonl'
        old.write_bytes(b'original')
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr)
        self.assertIn('exists', result.stderr)
        self.assertEqual(old.read_bytes(), b'original')
        self.assertEqual(list(self.out.iterdir()), [old])
        self.assertFalse(self.received)

    def test_invalid_cli_arguments_never_send_a_request(self):
        for timeout in ('0', '-1', 'nan', 'inf', '1e100'):
            with self.subTest(timeout=timeout):
                result = self.cli(timeout=timeout)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.out.exists())
        self.assertEqual(self.cli(model=' ').returncode, 2)
        self.origin = 'http://localhost:80'
        self.assertEqual(self.cli().returncode, 2)
        self.assertFalse(self.received)


class EndpointTests(unittest.TestCase):
    def test_only_numeric_loopback_origins(self):
        from run import endpoint
        self.assertEqual(endpoint('http://127.0.0.2:8123'), ('127.0.0.2', 8123))
        self.assertEqual(endpoint('http://[::1]:80'), ('::1', 80))
        for authority in ('localhost:1234', '192.0.2.1:80', '127.0.0.1@example.org',
                          'user@127.0.0.1', '127.0.0.1:0', '127.0.0.1:99999',
                          '127.0.0.1:80/path', '[::1]junk:80', '[::1%lo]:80',
                          '127.0.0.1?', '127.0.0.1#fragment'):
            with self.subTest(authority=authority), self.assertRaises(ValueError):
                endpoint('http://' + authority)
        with self.assertRaises(ValueError):
            endpoint('https://127.0.0.1:8123')
