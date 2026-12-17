#!/usr/bin/env python
"""Run decks through the original Fortran NEC and through NEC-81 (Python),
compare the reports, time both, and print HTML table rows for fidelity.html.

usage: fidelityTable.py [--fortran CMD] [--python CMD] [--repeat N] deck...

CMD is a command template with {deck} and {out}, run in a scratch directory
that holds a copy of the deck. Defaults:
  --python  "nec81 {deck} {out}"
  --fortran (none: with no Fortran given, Python is compared with itself,
             which only checks the script)
Examples:
  fidelityTable.py --fortran "./nec2 {deck} {out}" decks/*.nec
  # A Fortran NEC-81 that prompts for the input and output file names:
  fidelityTable.py --fortran \
    "printf '%s\\n%s\\n' {deck} {out} | ~/ham/nec/fortran/nec81" decks/*.nec
Decks that need extra files (e.g. GN 2 with a Sommerfeld grid) are not
supported here; compare those by hand with compareNec.py.
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time

from addDecimals import addDecimals
from compareNec import compare


def cards(path):
    codes = []
    for line in open(path, errors='replace'):
        c = re.split(r'[\s,]+', line.strip().upper())[0][:2]
        if c.isalpha() and c not in ('CM', 'CE', 'EN') and c not in codes:
            codes.append(c)
    return ' '.join(codes)


def fmtPair(a, b):
    """Format two times in the same unit, so a row can be compared at a
    glance: milliseconds when both are under a second, otherwise seconds."""
    if max(a, b) < 1.0:
        return f'{a * 1000:.0f} ms', f'{b * 1000:.0f} ms'
    return f'{a:.2f} s', f'{b:.2f} s'


def timed(template, deck, out, cwd, repeat):
    """Median run time; the output file is removed before every run because
    the original Fortran refuses to overwrite an existing file (it stops with
    "severe (10)"), which would make every run after the first look instant."""
    times, codes = [], []
    for _ in range(repeat):
        try:
            os.remove(os.path.join(cwd, out))
        except OSError:
            pass
        t0 = time.perf_counter()
        r = subprocess.run(template.format(deck=deck, out=out), shell=True,
                           cwd=cwd, capture_output=True, text=True)
        times.append(time.perf_counter() - t0)
        codes.append(r.returncode)
    return statistics.median(times), max(codes)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('decks', nargs='+')
    ap.add_argument('--fortran')
    ap.add_argument('--python', default='nec81 {deck} {out}')
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--no-normalize', action='store_true',
                    help='feed decks to both programs exactly as written')
    ap.add_argument('--keep', metavar='DIR',
                    help='save both reports as DIR/<deck>.fortran.out and .python.out')
    a = ap.parse_args()
    fortran = a.fortran or a.python
    rows, times = [], []
    for path in a.decks:
        name = os.path.splitext(os.path.basename(path))[0]
        with tempfile.TemporaryDirectory() as tmp:
            # A short fixed name: the original Fortran cannot open input
            # file names of 32 or more characters.
            deck = 'deck.nec'
            text = open(path, errors='replace').read()
            if not a.no_normalize:
                # The Fortran reads a real field without a decimal point with
                # implied decimals; give both programs identical numbers.
                text = addDecimals(text)
            open(os.path.join(tmp, deck), 'w').write(text)
            tf, rf = timed(fortran, deck, 'f.out', tmp, a.repeat)
            tp, rp = timed(a.python, deck, 'p.out', tmp, a.repeat)
            if a.keep:
                os.makedirs(a.keep, exist_ok=True)
                for tag, f in (('fortran', 'f.out'), ('python', 'p.out')):
                    if os.path.exists(os.path.join(tmp, f)):
                        shutil.copy(os.path.join(tmp, f),
                                    os.path.join(a.keep, f'{name}.{tag}.out'))
            try:
                r = compare(os.path.join(tmp, 'f.out'),
                            os.path.join(tmp, 'p.out'))
            except (OSError, ValueError) as e:
                print(f'<!-- {name}: {e} (exit {rf}/{rp}) -->')
                continue
        g = f"{r['gErr']:.3f} dB" if r['gErr'] is not None else 'no pattern'
        e = f"{r['eErr']:.1e}" if r['eErr'] is not None else 'n/a'
        ph = f"{r['phErr']:.3f}&deg;" if r['phErr'] is not None else 'n/a'
        rows.append(f'  <tr><td>{name}</td><td>{cards(path)}</td>'
                    f"<td>{r['zErr']:.1e}</td><td>{g}</td>"
                    f'<td>{e}</td><td>{ph}</td></tr>')
        for what, w in (('Z', r['zWhere']), ('gain', r['gWhere'])):
            if w:
                rows.append(f'  <!-- worst {what} at {w[0]}/{w[1]}: '
                            f'Fortran {w[2]:.4f}, Python {w[3]:.4f} -->')
        sf, sp = fmtPair(tf, tp)
        times.append(f'  <tr><td>{name}</td><td>{sf}</td><td>{sp}</td></tr>')
    print('<!-- agreement table rows -->')
    print('\n'.join(rows))
    print('\n<!-- run times (median of %d) -->' % a.repeat)
    print('  <tr><th>Model</th><th>Fortran</th><th>Python</th></tr>')
    print('\n'.join(times))


main()
