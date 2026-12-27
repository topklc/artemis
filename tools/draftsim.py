#!/usr/bin/env python3
"""Simulate when to stop drafting, on the confidences in t4.txt (see trace.py). Prints tok/s per rule and prompt.

draftsim.py [DRAFT_MS [ROUND_MS]]    ROUND_MS: time of a round with 0,1,2,3,4 drafts, for example 39.2,59.7,76.4,99.7,128.0"""
import collections
import sys

from trace import load

DRAFT_MS = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
ROUND_MS = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [39.2, 59.7, 76.4, 99.7, 128.0]
VERIFY_MS = [t - n * DRAFT_MS for n, t in enumerate(ROUND_MS)]
BIN_EDGES = [.0, .3, .5, .6, .7, .8, .9, .97, .995, 1.01]

segments = collections.OrderedDict()  # prompt -> rounds of all seeds
for prompt, _, _, _, rounds in load('t4.txt'):
    segments.setdefault(prompt, []).extend(rounds)


def confidence_bin(p):
    return next(i for i in range(len(BIN_EDGES)) if p < BIN_EDGES[i + 1])


def calibrate(prompts):
    """Measured acceptance per confidence bin."""
    counts = collections.defaultdict(lambda: [1, 2])
    for prompt in prompts:
        for confidences, accepted in segments[prompt]:
            for i in range(4):
                if accepted >= i:
                    c = counts[confidence_bin(confidences[i])]
                    c[0] += accepted > i
                    c[1] += 1
    return {i: ok / n for i, (ok, n) in counts.items()}


# A rule maps (confidences, accepted) of a round to (tokens sent to verification, draft passes run)

def fixed(n):
    return lambda confidences, accepted: (n, n)


def cutoff(n, p_min):
    def rule(confidences, accepted):
        for i in range(n):
            if confidences[i] < p_min:
                return i, i + 1
        return n, n
    return rule


def adaptive(n, calibration, ms_per_token):
    """Go on while the calibrated chance of acceptance pays for the longer verification."""
    def rule(confidences, accepted):
        chance = 1
        for i in range(n):
            extra_ms = VERIFY_MS[i + 1] - VERIFY_MS[i]
            # not even the best case (acceptance .93) pays for another draft pass
            if i and chance * .93 * ms_per_token < extra_ms + DRAFT_MS:
                return i, i
            chance *= calibration[confidence_bin(confidences[i])]
            if chance * ms_per_token <= extra_ms:
                return i, i + 1
        return n, n
    return rule


def oracle(n):
    return lambda confidences, accepted: (min(accepted, n), min(accepted, n))


def tokens_per_second(rule, prompt):
    tokens = ms = 0
    for confidences, accepted in segments[prompt]:
        verified, drafted = rule(confidences, accepted)
        tokens += 1 + min(verified, accepted)
        ms += VERIFY_MS[verified] + DRAFT_MS * drafted
    return tokens / ms * 1000


def main():
    # calibrate on the prompts of the other set
    set_a = [k for k in segments if k[-1] == 'A']
    set_b = [k for k in segments if k[-1] == 'B']
    calibration_a, calibration_b = calibrate(set_a), calibrate(set_b)
    print('calib', {BIN_EDGES[i]: round(v, 2) for i, v in sorted(calibrate(segments).items())})

    # name -> prompt -> rule
    rules = [('none', lambda prompt: fixed(0))]
    rules += [(f'n{n}', lambda prompt, n=n: fixed(n)) for n in (1, 2, 3)]
    rules += [(f'n{n} p{c}', lambda prompt, n=n, c=c: cutoff(n, c)) for n in (1, 2, 3, 4) for c in (.6, .75, .85, .92)]
    rules += [(f'smart{n} lam{ms}', lambda prompt, n=n, ms=ms: adaptive(n, calibration_b if prompt in set_a else calibration_a, ms))
              for n in (2, 3, 4) for ms in (27, 31, 35)]
    rules += [(f'oracle{n}', lambda prompt, n=n: oracle(n)) for n in (2, 4)]

    print('%-14s' % 'policy', ' '.join('%7s' % prompt for prompt in segments), '   mean')
    for name, rule_for in rules:
        speeds = [tokens_per_second(rule_for(prompt), prompt) for prompt in segments]
        print('%-14s' % name, ' '.join('%7.1f' % s for s in speeds), '%7.1f' % (len(speeds) / sum(1 / s for s in speeds)))


if __name__ == '__main__':
    main()
