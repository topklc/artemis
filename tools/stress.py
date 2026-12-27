#!/usr/bin/env python3
"""Parallel, cancelled, tool and long requests against a server with the options of run-qwen4.sh.

stress.py SERVER_BINARY    exits with 1 when a check fails, the server log goes to stress.log"""
import http.client
import json
import os
import sys
import threading
import traceback

from server import Server

PORT = 8097
OPTIONS = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.4', '--spec-draft-p-cont', '0.9',
           '-ub', '1024', '-cram', '4096']
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../llama.cpp/common/speculative.cpp')
READ_FILE = [{'type': 'function', 'function': {
    'name': 'read_file', 'description': 'Read a file',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}]

failed = []


def check(name, ok, info=''):
    print('ok  ' if ok else 'FAIL', name, info, flush=True)
    if not ok:
        failed.append(name)


def section(name, run, *args):
    """A request that fails is a failed check, also in a thread."""
    try:
        run(*args)
    except Exception:
        check(name, False, traceback.format_exc())


def math(server, i):
    for a, b in ((17, 23), (48, 19), (121, 7)):
        m, t = server.chat(f'What is {a + i} times {b}? Show the steps, then the result as a plain number without separators.', 250, 250, temperature=0)
        check(f'math slot-thread {i}', str((a + i) * b) in m['content'].replace(',', ''), f"{t['predicted_per_second']:.0f} t/s")


def cancelled_streams():
    body = json.dumps({'messages': [{'role': 'user', 'content': 'Count to 500 in words.'}], 'stream': True, 'max_tokens': 400})
    for _ in range(3):
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=60)
        c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        c.getresponse().read(600)
        c.close()


def tool_calls(server):
    for path in ('src/main.py', '/etc/hosts', 'notes.md'):
        m, _ = server.chat(f'Open {path} and tell me what it says.', 120, 250, temperature=0, tools=READ_FILE)
        calls = m.get('tool_calls') or []
        check('tool call ' + path, bool(calls) and json.loads(calls[0]['function']['arguments']).get('path') == path)


def long_prompt(server):
    with open(SOURCE) as f:
        source = f.read()[:60000]
    m, t = server.chat(f'Remember: the vault code is 7319-K.\n\n{source}\n\nWhat is the vault code? Then name one struct in the file.', 60, 250, temperature=0)
    check('long prompt', '7319-K' in m['content'], f"{t['prompt_n']} tokens, read {t['prompt_per_second']:.0f}, gen {t['predicted_per_second']:.1f} t/s")
    m, _ = server.chat('Say the word banana five times.', 40, 250, temperature=0)
    check('short after long', m['content'].lower().count('banana') >= 5)


def main():
    with Server(sys.argv[1], PORT, 'stress.log', OPTIONS) as server:
        threads = [threading.Thread(target=section, args=(f'math slot-thread {i}', math, server, i)) for i in (0, 1)]
        for t in threads:
            t.start()
        section('cancelled streams', cancelled_streams)  # while both slots are busy
        for t in threads:
            t.join()
        section('tool calls', tool_calls, server)
        section('long prompt', long_prompt, server)
        code = server.stop()
    check('server exit code', code == 0, code)
    print('FAILED ' + ', '.join(failed) if failed else 'all ok')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main()
