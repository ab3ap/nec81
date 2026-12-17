#!/usr/bin/env python
"""Write a decimal point on every integer-looking real field of a NEC deck.

The original Fortran reads a real field written without a decimal point with
implied decimal places (observed: a GW z of 10 became 0.0001, and an RP step
of 10 became 0.01), while NEC-81 in Python reads numbers as written. Decks
used to compare the two must therefore carry explicit decimal points.

usage: addDecimals.py deck.nec > deck_dec.nec
"""
import sys

# Number of leading integer fields per card; all others are real.
# Cards not listed have 4 integer fields (I1..I4), as in NEC-2.
NINTS = {'GW': 2, 'GM': 2, 'GR': 2, 'GS': 2, 'GX': 2, 'GA': 2, 'GH': 2,
         'GF': 1, 'GE': 1, 'SP': 2, 'SC': 2, 'XQ': 1, 'EK': 1, 'GN': 4}
SKIP = ('CM', 'CE', 'EN')


def fixLine(line):
    s = line.rstrip('\n')
    parts = s.split(None, 1)
    if not parts or parts[0][:2].upper() in SKIP or len(parts) == 1:
        return s
    code = parts[0][:2].upper()
    if not code.isalpha():
        return s
    nInts = NINTS.get(code, 4)
    sep = ',' if ',' in parts[1] else None
    fields = parts[1].split(',') if sep else parts[1].split()
    out = []
    for i, f in enumerate(fields):
        t = f.strip()
        if i >= nInts and t.lstrip('+-').isdigit():
            f = f.replace(t, t + '.0')
        out.append(f)
    return parts[0] + ' ' + (',' if sep else ' ').join(out)


def addDecimals(text):
    return '\n'.join(fixLine(l) for l in text.split('\n'))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.stdout.write(addDecimals(open(sys.argv[1]).read()))
