#!/usr/bin/env python3
"""Turn the output of test-backend-ops perf (stdin) into one line per matrix, for mv.sh and moe.sh.

optable.py LABEL N    microseconds with 1 to N tokens"""
import re
import sys

LINE = re.compile(r'type_a=(\w+),.*?m=(\d+),n=(\d+),k=(\d+).*?([\d.]+) us/run')


def main():
    label, n_max = sys.argv[1], int(sys.argv[2])
    rows = {}
    for line in sys.stdin:
        m = LINE.search(re.sub(r'\x1b\[[0-9;]*m', '', line))
        if m:
            type_a, rows_m, n, k, us = m.groups()
            rows.setdefault((type_a, rows_m, k), {})[int(n)] = float(us)
    if not rows:
        sys.exit('no results: does the type exist, and is the GPU Vulkan0?')
    for (type_a, rows_m, k), us in rows.items():
        print(f'{label:10s} {type_a:7s} m={rows_m:6s} k={k:5s}', ' '.join(f'{us.get(n, 0):8.1f}' for n in range(1, n_max + 1)))


if __name__ == '__main__':
    main()
