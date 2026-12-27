#!/usr/bin/env python3
"""Start a server on port 8099, run prompts on it, stop it and print one line of tok/s.

bench.py LABEL SERVER_BINARY N_MAX [options]    N_MAX = 0 turns speculative decoding off
The server log goes to LABEL.log."""
import argparse
import glob
import os

from server import Server

PROMPTS_A = {
    'code': 'Write a Python class implementing an LRU cache with TTL expiry, thread safety, and a full set of pytest unit tests. Only output code.',
    'prose': 'Write a short story about a lighthouse keeper who discovers something strange in the fog.',
    'think': 'A train leaves A at 60 km/h, another leaves B 300 km away at 90 km/h thirty minutes later toward A. A bird flies between them at 120 km/h starting with the first train. How far does the bird fly? Explain step by step.',
}
PROMPTS_B = {
    'code': 'Refactor this into clean, typed Python with error handling and explain nothing:\n\ndef f(p):\n  r={}\n  for l in open(p):\n    a=l.split(",")\n    if a[0] in r: r[a[0]].append(float(a[2]))\n    else: r[a[0]]=[float(a[2])]\n  for k in r: print(k,sum(r[k])/len(r[k]),max(r[k]))\n\nThen add an argparse CLI and a unittest file.',
    'prose': 'Write an opinionated essay about why small towns lose their bookshops and whether anyone should care.',
    'think': 'My laptop on Linux wakes from suspend with no Wi-Fi about one time in five. Work out how to find the cause and what to try first.',
}
LONG_SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), '../llama.cpp/common/speculative.cpp')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('label')
    p.add_argument('bin')
    p.add_argument('nmax', type=int, help='most draft tokens')
    p.add_argument('--env', action='append', default=[], metavar='K=V')
    p.add_argument('--args', default='', help='more server options, in one string')
    p.add_argument('--ctx', default='262144')
    p.add_argument('--n', type=int, default=250, help='tokens per answer')
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--temp', type=float, default=1.0)
    p.add_argument('--spec', default='draft-mtp')
    p.add_argument('--set', default='a', choices=['a', 'b', 'ab'], help='prompts')
    p.add_argument('--long', action='store_true', help='one long prompt instead, also prints its reading speed')
    p.add_argument('--save', action='store_true', help='write the answers to LABEL.PROMPT.SEED.txt')
    return p.parse_args()


def select_prompts(args):
    if args.long:
        with open(LONG_SOURCE) as f:
            source = f.read()[:48000]
        return {'long': f'Here is a source file:\n\n{source}\n\nExplain what the main classes do, then write a refactored version of the first large function.'}
    if args.set == 'ab':
        return {**{k + 'A': q for k, q in PROMPTS_A.items()}, **{k + 'B': q for k, q in PROMPTS_B.items()}}
    return PROMPTS_A if args.set == 'a' else PROMPTS_B


def run_prompt(server, args, name, prompt, trace):
    """All seeds of one prompt, returns its part of the result line."""
    thinking = {'chat_template_kwargs': {'enable_thinking': True}} if name.startswith('think') else {}
    n = ms = drafted = accepted = 0
    reading = []
    for seed in range(1, args.seeds + 1):
        message, t = server.chat(prompt, args.n, seed=seed, temperature=args.temp, top_p=.95, top_k=20, min_p=0, cache_prompt=False, **thinking)
        n += t['predicted_n']
        ms += t['predicted_ms']
        drafted += t.get('draft_n', 0)
        accepted += t.get('draft_n_accepted', 0)
        reading.append(t['prompt_per_second'])
        if trace:
            # the server appends one line per round, this line closes the segment (see trace.py)
            with open(trace, 'a') as f:
                f.write(f"# {name} {seed} {t['predicted_n']} {t['predicted_ms']:.1f}\n")
        if args.save:
            with open(f'{args.label}.{name}.{seed}.txt', 'w') as f:
                f.write((message.get('reasoning_content') or '') + '\n====\n' + (message.get('content') or ''))
    result = f'{name} {n / ms * 1000:5.1f} t/s'
    if drafted:
        result += f' acc {accepted / drafted:.0%} len {n / (n - accepted):.2f}'
    if args.long:
        result += f' pp {sum(reading) / len(reading):.0f}'
    return result


def gtt_used_gib():
    with open(glob.glob('/sys/class/drm/card*/device/mem_info_gtt_used')[0]) as f:
        return int(f.read()) / 2**30


def main():
    args = parse_args()
    env = dict(e.split('=', 1) for e in args.env)
    if 'X5_TRACE_SPEC' in env:
        env['X5_TRACE_SPEC'] = os.path.abspath(env['X5_TRACE_SPEC'])  # the server runs in another folder
    spec = ['--spec-type', args.spec, '--spec-draft-n-max', str(args.nmax)] if args.nmax else ['--spec-type', 'none']
    options = [*spec, '-ub', '2048', '-cram', '0', *args.args.split()]
    with Server(args.bin, 8099, args.label + '.log', options, args.ctx, env) as server:
        server.chat('Say hi', 40, seed=1, temperature=args.temp, cache_prompt=False)
        trace = server.env.get('X5_TRACE_SPEC')
        results = [run_prompt(server, args, name, prompt, trace) for name, prompt in select_prompts(args).items()]
        print(f'{args.label:28s} n{args.nmax} | {" | ".join(results)} | GTT {gtt_used_gib():.1f}', flush=True)


if __name__ == '__main__':
    main()
