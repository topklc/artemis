#!/usr/bin/env python3
"""Draft confidences recorded by bench.py with --env X5_TRACE_SPEC=tN.txt, one file per draft length N = 1-4.

trace.py    reads t1.txt to t4.txt, prints ms per round and how often a draft is accepted by confidence"""
import collections


def load(file):
    """[(prompt, seed, tokens, ms, rounds)], a round is (confidences, accepted)"""
    segments = []
    rounds = []
    with open(file) as f:
        for line in f:
            if line[0] == '#':
                _, prompt, seed, n, ms = line.split()
                segments.append((prompt, int(seed), int(n), float(ms), rounds))
                rounds = []
            else:
                confidences, accepted = line.split('|')
                rounds.append(([float(x) for x in confidences.split()], int(accepted)))

    # the first segment also holds the warmup request: keep the last rounds that add up to n tokens
    prompt, seed, n, ms, rounds = segments[0]
    tokens = 0
    keep = []
    for r in reversed(rounds):
        if tokens >= n - 1:
            break
        keep.append(r)
        tokens += r[1] + 1
    segments[0] = (prompt, seed, n, ms, keep[::-1])
    return segments


def main():
    traces = {n: load(f't{n}.txt') for n in (1, 2, 3, 4)}

    print('ms per round')
    for n, segments in traces.items():
        times = collections.defaultdict(lambda: [0, 0])  # prompt -> [ms, rounds]
        for prompt, _, _, ms, rounds in segments:
            times[prompt][0] += ms
            times[prompt][1] += len(rounds)
        mean = sum(ms for ms, _ in times.values()) / sum(count for _, count in times.values())
        print(n, {prompt: round(ms / count, 1) for prompt, (ms, count) in times.items()}, 'all', round(mean, 1))

    for pos in range(4):
        bins = collections.defaultdict(lambda: [0, 0])  # tenth of the confidence -> [drafted, accepted]
        for segments in traces.values():
            for *_, rounds in segments:
                for confidences, accepted in rounds:
                    if len(confidences) > pos and accepted >= pos:
                        b = bins[min(9, int(confidences[pos] * 10))]
                        b[0] += 1
                        b[1] += accepted > pos
        print('pos', pos + 1, ' '.join(f'{i / 10:.1f}:{ok / n:.2f}({n})' for i, (n, ok) in sorted(bins.items())))


if __name__ == '__main__':
    main()
