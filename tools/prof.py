#!/usr/bin/env python3
"""GPU time per operation from server logs made with GGML_VK_PERF_LOGGER=1.

prof.py LOG...    T1-T4 are target passes with 1-4 tokens, D1-D4 are draft passes, times in ms per pass"""
import collections
import re
import statistics
import sys

LINE = re.compile(r'(.*?): (\d+) x ([\d.]+) us(?: = ([\d.]+) us)?')
VOCAB = '248320'  # rows of the output head
GROUPS = [
    ('experts', lambda op: op.startswith('EXPERT')),
    ('dense q8_0 (HC+shexp)', lambda op: ' q8_0 ' in op),
    ('head', lambda op: VOCAB in op),
    ('dense other MUL_MAT', lambda op: op.startswith('MUL_MAT') and ' q8_0 ' not in op and VOCAB not in op),
]


def category(name):
    """The name of an operation without the parts that change with the batch size."""
    name = re.sub(r' batch=\d+', '', name)
    m = re.search(r'MUL_MAT_ID(?:_VEC)? (\S+) m=(\d+)', name)
    if m:
        return f"EXPERT {m[1]} {'down' if m[2] == '2048' else 'gate/up'}"
    m = re.match(r'(MUL_MAT_ID_MUL|MUL_MAT_ID_VEC|MUL_MAT_ID|MUL_MAT_VEC\w*|MUL_MAT\w*) ?(\S+)? ?(.*)', name)
    if m:
        shape = re.sub(r'\bn=\d+ ?', '', m[3])
        return f'{m[1]} {m[2]} {shape}'
    return re.split(r' (dst|q)\(|\(', name)[0]


def read_passes(files):
    """(kind, {operation: ms}) for every graph of up to 4 tokens."""
    for file in files:
        with open(file, errors='replace') as f:
            blocks = f.read().split('Vulkan Timings:')[1:]
        for block in blocks:
            ops = collections.Counter()
            is_target = False
            n_tokens = 1
            for line in block.splitlines():
                m = LINE.match(line)
                if not m or m[1].startswith('Total'):
                    continue
                name = m[1]
                ops[category(name)] += float(m[4] or m[3]) / 1000
                is_target = is_target or 'GDN' in name
                n = re.search(r'q8_0 m=8192 n=(\d+)', name)
                if n:
                    n_tokens = int(n[1])
            if n_tokens <= 4:
                yield f"{'T' if is_target else 'D'}{n_tokens}", ops


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    totals = collections.defaultdict(list)            # kind -> ms of every pass
    sums = collections.defaultdict(collections.Counter)  # kind -> operation -> ms over all passes
    for kind, ops in read_passes(sys.argv[1:]):
        totals[kind].append(sum(ops.values()))
        sums[kind].update(ops)
    print({k: (len(v), round(statistics.median(v), 2)) for k, v in sorted(totals.items())})

    def mean(kind, op):
        return sums[kind][op] / len(totals[kind])

    targets = [k for k in ('T1', 'T2', 'T3', 'T4') if k in totals]
    if targets:
        ops = {op for k in targets for op in sums[k]}
        for name, belongs in GROUPS:
            print('GROUP %-56s' % name + ''.join('%8.2f' % sum(mean(k, op) for op in ops if belongs(op)) for k in targets))
        print('GROUP total mean'.ljust(62) + ''.join('%8.2f' % (sum(totals[k]) / len(totals[k])) for k in targets))
        for op in sorted(ops, key=lambda op: (-mean(targets[-1], op), op))[:42]:
            print(f'{op[:62]:62s}' + ''.join(f'{mean(k, op):8.2f}' for k in targets))
    for kind in totals:
        if kind[0] == 'D':
            print('--', kind)
            for op in sorted(sums[kind], key=lambda op: (-mean(kind, op), op))[:12]:
                print(f'  {op[:60]:60s}{mean(kind, op):7.2f}')


if __name__ == '__main__':
    main()
