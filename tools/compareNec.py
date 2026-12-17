#!/usr/bin/env python
"""Compare two NEC output reports (e.g. original Fortran vs. NEC-81 Python).

usage: compareNec.py fortran.out python.out [name]

Compares, per report: the antenna input parameters (impedance) and the
radiation pattern total gain (dB). Prints one summary line suitable for a
table, then the worst-case location for each quantity.
"""
import re
import sys

NUM = r'[-+]?\d\.\d+E[+-]\d+'
IMP = re.compile(r'\n[ \t]+(\d+)[ \t]+(\d+)[ \t]+((?:' + NUM + r'[ \t]*){6,})')
PAT = re.compile(
    r'\n\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+'
    r'(-?\d+\.\d+)\s')


PATE = re.compile(
    r'^[ \t]+(-?\d+\.\d+)[ \t]+(-?\d+\.\d+)[ \t]+(?:-?\d+\.\d+[ \t]+){3}'
    r'[^\n]*?(' + NUM + r')[ \t]+(-?\d+\.\d+)[ \t]+(' + NUM + r')[ \t]+'
    r'(-?\d+\.\d+)[ \t]*$', re.M)


def parseFields(path):
    """E(theta) and E(phi) magnitude/phase per pattern point, in order."""
    text = open(path, errors='replace').read()
    out = []
    for block in text.split('RADIATION PATTERNS')[1:]:
        block = block.split('FREQUENCY')[0] if 'FREQUENCY' in block else block
        for m in PATE.finditer(block):
            out.append((float(m.group(3)), float(m.group(4)),
                        float(m.group(5)), float(m.group(6))))
    return out


def parse(path):
    text = open(path, errors='replace').read()
    imps = []
    for m in IMP.finditer(text):
        v = [float(x) for x in re.findall(NUM, m.group(3))]
        imps.append((int(m.group(1)), int(m.group(2)), complex(v[4], v[5])))
    pats = []
    for block in text.split('RADIATION PATTERNS')[1:]:
        block = block.split('FREQUENCY')[0] if 'FREQUENCY' in block else block
        for m in PAT.finditer(block):
            pats.append((float(m.group(1)), float(m.group(2)),
                         float(m.group(5))))
    return imps, pats


def compare(fortranPath, pythonPath):
    """Return worst-case differences between two reports."""
    (zf, pf), (zp, pp) = parse(fortranPath), parse(pythonPath)
    if len(zf) != len(zp) or len(pf) != len(pp):
        raise ValueError(f'different numbers of rows (Z {len(zf)} vs '
                         f'{len(zp)}, pattern {len(pf)} vs {len(pp)})')
    zErr, zWhere = 0.0, None
    for a, b in zip(zf, zp):
        e = abs(a[2] - b[2]) / max(abs(a[2]), 1e-30)
        if e > zErr:
            zErr, zWhere = e, (a[0], a[1], a[2], b[2])
    gErr, gWhere = 0.0, None
    for a, b in zip(pf, pp):
        if a[2] < -100 or b[2] < -100:
            continue  # skip nulls printed as -999.99
        e = abs(a[2] - b[2])
        if e > gErr:
            gErr, gWhere = e, (a[0], a[1], a[2], b[2])
    eErr = phErr = None
    ef, ep = parseFields(fortranPath), parseFields(pythonPath)
    if len(ef) == len(pf) and len(ep) == len(pp) and ef:
        eErr = phErr = 0.0
        for comp in (0, 2):  # E(theta), E(phi)
            peak = max(a[comp] for a in ef)
            for a, b in zip(ef, ep):
                if peak > 0 and a[comp] > 1e-3 * peak:
                    eErr = max(eErr, abs(a[comp] - b[comp]) / a[comp])
                    d = abs(a[comp + 1] - b[comp + 1]) % 360.0
                    phErr = max(phErr, min(d, 360.0 - d))
    return dict(zErr=zErr, zWhere=zWhere, nz=len(zf), eErr=eErr,
                phErr=phErr,
                gErr=gErr if pf else None, gWhere=gWhere, ng=len(pf))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    name = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
    try:
        r = compare(sys.argv[1], sys.argv[2])
    except ValueError as e:
        sys.exit(f'{name}: {e}')
    print(f"{name}: max |dZ|/|Z| = {r['zErr']:.2e} ({r['nz']} rows); "
          f"max |d gain| = {r['gErr']:.3f} dB ({r['ng']} points)")
    if r['eErr'] is not None:
        print(f"  max |dE|/|E| = {r['eErr']:.2e}, max phase diff = "
              f"{r['phErr']:.3f} deg (points above 0.1% of peak)")
    if r['zWhere']:
        w = r['zWhere']
        print(f'  worst Z   tag/seg {w[0]}/{w[1]}: {w[2]:.4f} vs {w[3]:.4f}')
    if r['gWhere']:
        w = r['gWhere']
        print(f'  worst gain theta/phi {w[0]}/{w[1]}: '
              f'{w[2]:.2f} vs {w[3]:.2f} dB')


if __name__ == '__main__':
    main()
