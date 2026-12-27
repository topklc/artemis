#!/usr/bin/env python3
"""Compare two builds (or two settings of one build) in alternating runs: A B B A A B ...

ab.py SERVER_A SERVER_B [--part gen,follow,read] [--pairs 3] [--env-b K=V] [--args-b "..."]

Every run starts a server with the options of run-qwen4.sh, does the parts and stops it. Parts:
  gen     fixed prompts answered greedily: ms per pass and tok/s
  follow  a few new tokens after a cached beginning, like a short follow-up message or tool result
  read    one long prompt: reading speed, and ms per pass after it
Prints the change from A to B with a 95% interval.
Compare ms per pass when the texts differ: rounding changes how many drafts are accepted.
Refuses to run on battery, while something compiles or while another model is loaded."""
import argparse
import glob
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time

from bench import LONG_SOURCE, PROMPTS_A, PROMPTS_B
from server import Server

PORT = 8098
OPTIONS = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.4', '--spec-draft-p-cont', '0.9',
           '-ub', '1024', '-cram', '0']
BUSY = ('ninja', 'cc1plus', 'cc1', 'glslc', 'vulkan-shaders-', 'ld', 'llama-server', 'llama-perplexit', 'llama-bench', 'test-backend-op')
PARTS = ('gen', 'follow', 'read')
FOLLOW_UPS = (8, 16, 20, 24, 28, 36, 48)  # new tokens after a cached beginning, the server reads the last 4 in their own pass
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18, 15: 2.13, 20: 2.09, 30: 2.04}


def read(pattern):
    files = glob.glob(pattern)
    if not files:
        return ''
    with open(files[0]) as f:
        return f.read().strip()


def problems():
    """Reasons why a measurement would be wrong now."""
    names = subprocess.run(['ps', '-eo', 'comm='], capture_output=True, text=True, check=True).stdout.split('\n')
    found = sorted({n.strip() for n in names if n.strip() in BUSY})
    if read('/sys/class/power_supply/AC/online') == '0':
        found.append('on battery')
    return found


def run_gen(server, args, result, texts):
    n = ms = passes = 0
    prompts = {**{k + 'A': p for k, p in PROMPTS_A.items()}, **{k + 'B': p for k, p in PROMPTS_B.items()}}
    for name, prompt in prompts.items():
        thinking = {'chat_template_kwargs': {'enable_thinking': True}} if name.startswith('think') else {}
        message, t = server.chat(prompt, args.n, seed=1, temperature=0, cache_prompt=False, **thinking)
        texts.append((message.get('reasoning_content') or '') + (message.get('content') or ''))
        n += t['predicted_n']
        ms += t['predicted_ms']
        passes += t['predicted_n'] - t.get('draft_n_accepted', 0)
    result['ms per pass'] = ms / passes
    result['tok/s'] = n / ms * 1000


def run_follow(server, args, result, texts):
    """The prompt grows by a chunk of real text each time, so that only the chunk is new. The state of the model cannot be
    rewound, a different ending would read everything after the last checkpoint again."""
    with open(LONG_SOURCE) as f:
        tokens = server.request('/tokenize', {'content': f.read()[:20000]})['tokens']
    end = 512
    times = {k: [] for k in FOLLOW_UPS}

    def feed():
        body = {'prompt': tokens[:end], 'n_predict': 1, 'temperature': 0, 'cache_prompt': True, 'id_slot': 0}
        return server.request('/completion', body)['timings']

    feed()
    for _ in range(args.follow):
        for k in FOLLOW_UPS:
            end += k
            t = feed()
            if t['prompt_n'] != k:
                sys.exit(f"follow-up of {k} tokens read {t['prompt_n']}: the beginning did not come from the cache")
            times[k].append(t['prompt_ms'])
    for k in FOLLOW_UPS:
        result[f'follow-up of {k} tokens, ms'] = statistics.median(times[k])


def run_read(server, args, result, texts):
    with open(LONG_SOURCE) as f:
        source = f.read()[:args.chars]
    message, t = server.chat(f'Here is a source file:\n\n{source}\n\nExplain what the main classes do.', args.n, temperature=0, cache_prompt=False)
    texts.append(message.get('content') or '')
    result[f"reading {t['prompt_n']} tokens, tok/s"] = t['prompt_per_second']
    result['ms per pass after it'] = t['predicted_ms'] / (t['predicted_n'] - t.get('draft_n_accepted', 0))


def run(binary, env, args, options, log):
    """One server start, returns {metric: value} and the hash of all answers."""
    before = problems()
    if before:
        sys.exit('not measuring: ' + ', '.join(before))
    result = {}
    texts = []
    with Server(binary, PORT, log, [*OPTIONS, *options.split()], args.ctx, env) as server:
        server.chat('Say hi', 60, temperature=0, cache_prompt=False)
        for part in args.part:
            {'gen': run_gen, 'follow': run_follow, 'read': run_read}[part](server, args, result, texts)
        result['_temp'] = int(read('/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input') or 0) / 1000
    after = problems()
    if after:
        sys.exit('run is not valid, something started meanwhile: ' + ', '.join(after))
    return result, hashlib.sha256('\0'.join(texts).encode()).hexdigest()[:12]


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('stopped'))  # a timeout also stops the server
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--pairs', type=int, default=3)
    p.add_argument('--part', default='gen', type=lambda v: v.split(','), help='gen, follow, read, or several with commas')
    p.add_argument('--n', type=int, default=120, help='tokens per answer')
    p.add_argument('--follow', type=int, default=6, help='repeats of every follow-up prompt')
    p.add_argument('--chars', type=int, default=16000, help='length of the long prompt')
    p.add_argument('--ctx', default='32768', help='run-qwen4.sh has 262144, a small one loads faster and is as fast')
    p.add_argument('--env-a', action='append', default=[], metavar='K=V')
    p.add_argument('--env-b', action='append', default=[], metavar='K=V')
    p.add_argument('--args-a', default='')
    p.add_argument('--args-b', default='')
    p.add_argument('--out', default='ab', help='name of the logs and of the .jsonl with every run')
    args = p.parse_args()
    if not set(args.part) <= set(PARTS):
        p.error('parts are ' + ', '.join(PARTS))
    sides = {'A': (args.a, dict(e.split('=', 1) for e in args.env_a), args.args_a),
             'B': (args.b, dict(e.split('=', 1) for e in args.env_b), args.args_b)}

    runs = {'A': [], 'B': []}
    hashes = {'A': set(), 'B': set()}
    for i in range(args.pairs):
        for side in ('AB' if i % 2 == 0 else 'BA'):
            binary, env, options = sides[side]
            result, text = run(binary, env, args, options, f'{args.out}.{side}.log')
            runs[side].append(result)
            hashes[side].add(text)
            with open(args.out + '.jsonl', 'a') as f:
                f.write(json.dumps({'time': time.strftime('%F %T'), 'side': side, 'binary': os.path.abspath(binary), 'env': env,
                                    'args': options, 'text': text, **result}) + '\n')
            print(side, ' | '.join(f'{k} {v:.2f}' for k, v in result.items() if k[0] != '_'), f"| {result['_temp']:.0f} C text {text}", flush=True)

    print(f"\n{'':34s}{'A':>9s}{'B':>9s}{'change':>10s}   95% interval")
    for metric in runs['A'][0]:
        if metric.startswith('_') or any(metric not in r for r in runs['B']):
            continue
        a = [r[metric] for r in runs['A']]
        b = [r[metric] for r in runs['B']]
        change = [100 * (y / x - 1) for x, y in zip(a, b)]
        line = f'{metric:34s}{statistics.mean(a):9.2f}{statistics.mean(b):9.2f}{statistics.mean(change):+9.2f}%'
        if len(change) > 1:
            df = len(change) - 1
            t95 = T95[max(k for k in T95 if k <= df)]
            line += f'   +- {t95 * statistics.stdev(change) / math.sqrt(len(change)):.2f}%'
        print(line)
    if hashes['A'] | hashes['B'] != {hashlib.sha256(b'').hexdigest()[:12]}:  # the part follow has no text
        same = hashes['A'] == hashes['B'] and len(hashes['A']) == 1
        print('texts:', 'identical' if same else f"A {sorted(hashes['A'])} B {sorted(hashes['B'])}")


if __name__ == '__main__':
    main()
