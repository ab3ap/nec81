#!/usr/bin/env python
"""Image-theory check for wires that touch a perfect ground plane.

A vertical monopole of length L over a perfect ground (GN 1) must have half the
input impedance of a free-space dipole of length 2L, and the same current
distribution at half the voltage. Elevated wires pass; a wire that touches
ground does not (the ratio below should be 1.00).

usage: groundImageTest.py
"""
import re
import subprocess
import tempfile
import os

NUM = r'[-+]?\d\.\d+E[+-]\d+'


def zin(deck):
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, 't.nec'), 'w').write(deck)
        subprocess.run('nec81 t.nec t.out', shell=True, cwd=tmp,
                       capture_output=True)
        t = open(os.path.join(tmp, 't.out')).read()
    m = re.search(r'\n[ \t]+1[ \t]+\d+[ \t]+((?:' + NUM + r'[ \t]*){6,})', t)
    v = re.findall(NUM, m.group(1))
    return complex(float(v[4]), float(v[5]))


def mono(n, z0):
    return (f'CM m\nCE\nGW 1,{n},0.0,0.0,{z0},0.0,0.0,{z0 + 5.0},0.002\n'
            'GE 1\nGN 1\nFR 0,1,0,0,14.2\nEX 0,1,1,0,1.0,0.0\nXQ\nEN\n')


def dipole(n):
    return (f'CM d\nCE\nGW 1,{2 * n - 1},0.0,0.0,-5.0,0.0,0.0,5.0,0.002\n'
            f'GE 0\nFR 0,1,0,0,14.2\nEX 0,1,{n},0,1.0,0.0\nXQ\nEN\n')


print('monopole touching ground vs half of a free-space dipole of twice '
      'the length')
for n in (11, 21, 41, 81):
    zm, zd = zin(mono(n, 0.0)), zin(dipole(n)) / 2
    print(f'  N={n:3d}: monopole {zm:.2f}  half dipole {zd:.2f}  '
          f'|ratio| {abs(zm / zd):.4f}')
