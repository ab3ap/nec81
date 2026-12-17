#!/usr/bin/env python
"""Write a large NEC deck to stdout, for timing runs.

usage: makeMeshDeck.py N > mesh_N.nec

A flat wire-mesh reflector, (N+1) x (N+1) nodes 0.1 m apart in the y-z plane,
every edge a one-segment wire, with a half-wave dipole a quarter wavelength in
front of it, at 299.79 MHz (1 m wavelength) in free space. The model has
2*N*(N+1) + 21 segments:

    N = 10   241 segments        N = 20    861 segments
    N = 14   441 segments        N = 28   1595 segments

Every real field has an explicit decimal point, so the original Fortran reads
the same numbers this port does. All mesh edges share tag 1 and the dipole is
tag 2: the original Fortran misreads a comma-delimited GW card whose tag has
three digits (found at tag 100), and tags need not be unique.
"""
import sys

D = 0.1          # mesh spacing, m
R = 0.002        # wire radius, m


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) < 1:
        sys.exit(__doc__)
    n = int(sys.argv[1])
    out = [f'CM Wire-mesh reflector, {n} x {n} cells, with a dipole feed',
           f'CM {2 * n * (n + 1) + 21} segments', 'CE']
    tag = 1
    c = n / 2.0

    def node(i, j):
        return (i - c) * D, (j - c) * D

    def wire(a, b):
        (y1, z1), (y2, z2) = a, b
        out.append(f'GW 1,1,0.0,{y1:.5f},{z1:.5f},0.0,{y2:.5f},{z2:.5f},{R}')

    for j in range(n + 1):
        for i in range(n):
            wire(node(i, j), node(i + 1, j))
    for i in range(n + 1):
        for j in range(n):
            wire(node(i, j), node(i, j + 1))
    out.append(f'GW 2,21,0.25,0.0,-0.235,0.25,0.0,0.235,{R}')
    out += ['GE 0', 'FR 0,1,0,0,299.792458,0.0',
            'EX 0,2,11,0,1.0,0.0', 'RP 0,19,37,1000,0.0,0.0,10.0,10.0',
            'EN']
    print('\n'.join(out))


main()
