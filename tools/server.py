"""The llama-server that bench.py and stress.py start: the setup of ~/models/run-qwen4.sh on a port of its own."""
import json
import os
import signal
import subprocess
import time
import urllib.request

MODELS = os.path.expanduser('~/models')
QWEN4 = MODELS + '/qwen4-gsq-rco'
NO_THINKING = {'enable_thinking': False, 'reasoning_effort': 'off'}


class Server:
    """with Server(binary, port, log, [options]) as s: s.chat(...)"""

    def __init__(self, binary, port, log, options=(), ctx=262144, env=None):
        self.url = f'http://127.0.0.1:{port}'
        self.port = port
        self.log = log
        self.env = {'LLAMA_X5_CACHE': MODELS + '/x5-cache', **os.environ, **(env or {})}
        self.cmd = [
            os.path.abspath(binary),
            '-m', QWEN4 + '/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf',
            '--ple', QWEN4 + '/Qwen4-35B-A3B-PLE-shared.gguf', '--alias', 'qwen4',
            '-ot', 'per_layer_token_embd=CPU', '-ngl', '99', '--no-host', '-lm', 'mmap',
            '-c', str(ctx), '-np', '2', '--kv-unified', '--jinja', '-fa', 'on',
            '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0', '-b', '2048',
            '--host', '127.0.0.1', '--port', str(port), *options]

    def __enter__(self):
        with open(self.log, 'w') as log:
            self.process = subprocess.Popen(self.cmd, env=self.env, stdout=log, stderr=log, cwd='/tmp')
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc):
        self.stop()

    def _wait_until_ready(self, timeout=400):
        end = time.time() + timeout
        while time.time() < end:
            if self.process.poll() is not None:
                raise SystemExit(f'server exited with {self.process.returncode}, see {self.log}')
            try:
                self.request('/health', timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise SystemExit(f'server not ready after {timeout} s, see {self.log}')

    def stop(self):
        """Stop the server and return its exit code."""
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        return self.process.returncode

    def request(self, path, body=None, timeout=900):
        data = json.dumps(body).encode() if body else None
        r = urllib.request.Request(self.url + path, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return json.load(f)

    def chat(self, prompt, max_tokens, timeout=900, **params):
        """One chat request, returns (message, timings)."""
        body = {'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_tokens,
                'chat_template_kwargs': NO_THINKING, **params}
        r = self.request('/v1/chat/completions', body, timeout)
        return r['choices'][0]['message'], r['timings']
