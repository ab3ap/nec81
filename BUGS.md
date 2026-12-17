# NEC-81 2.2.0: bugs found while building the new web pages

Tested with the supplied wheel `nec81-2.2.0-py3-none-any.whl`, Python 3.12,
matplotlib 3.11.2. Patched files in this folder are drop-in replacements.

| # | Where | Symptom | Status |
|---|-------|---------|--------|
| 1 | `plots3d.py` lines 194, 329, 399, 649 | Any plot run (`--plots3d`, GUI plots) raises `AttributeError: module 'matplotlib.cm' has no attribute 'get_cmap'` | Fixed: `plots3d.py` |
| 2 | `necApi.py` `run()` / `toDeck()` | Builder models fail or silently return zeros unless the caller adds `comment()`, `commentEnd()`, and `execute()` (or an `RP` request) | Fixed: `necApi.py` |
| 3 | `load.py` lines 8 and 114 | `NameError: name 'zintVec' is not defined`. Hits every `LD` type 5 load, including `copperLoad()` | Fixed in the 6 Dec wheel |
| 4 | `mainsa.py` ~line 1120 | Geometry plot annotation with several sources shows the first source's tag/segment but the last source's impedance and VSWR | Fixed: `mainsa.py` |
| 5 | `mainsa.py` line 1041 | Every deck with an `NT` or `TL` card crashes: `TypeError: only 0-dimensional arrays can be converted to Python scalars` (`int(state.ntyp)` on an array) | Fixed: `mainsa.py` |
| 6 | `necState.py` lines 154-160, `netwk.py` | After 5 is fixed, `NT`/`TL` decks still crash: `IndexError: index 99 is out of bounds for axis 0 with size 30`. `netwk.py` uses NDIMNP = 101 but the network work arrays are sized 30 | Fixed: `necState.py` |
| 7 | `netwk.py` `cabc()` (two places), `cmset.py` load fill (two places) | A segment tied to ground has its current wrong: input impedance about 14% high for a monopole touching ground, segment current about 12% low | Fixed: `netwk.py`, `cmset.py` |

## 1. Removed matplotlib colormap call

`matplotlib.cm.get_cmap` was removed in matplotlib 3.9, and `[full]`/`[plots]`
install the latest matplotlib. Fix: `colormaps["turbo"]`, with `colormaps`
added to the four local `from matplotlib import cm ...` lines (works on
matplotlib 3.5 and later). Verified by generating `antennaGeometry3d`,
`radiationPatternWireframe3d`, `polarCuts`, and `frequencySweep` from
`06_6m_5el_yagi.nec` and an 11-point sweep.

Repro: `nec81 06_6m_5el_yagi.nec y.out --plots3d`

## 2. Builder deck is not a valid NEC deck unless the caller knows the rules

NEC requires a comment block (`CM`/`CE`) before geometry and needs `XQ`, `RP`,
`NE`, or `NH` to trigger a solve. The builder emits neither on its own:

- No `CE`: the solver treats the first geometry cards as comments and then
  fails with `ValueError: I/O operation on closed file` inside `run()`.
- `CM`/`CE` present but no `XQ`/`RP`: nothing is solved, `impedances_Ohm` is
  `0j`, and `vswr()` returns about 2e12 with no warning.

The documented examples in `necApi.html` did neither, so they failed.

Fix: `toDeck()` now prepends `CM`/`CE` when no `CE` is present and inserts
`XQ` before `EN` when no `XQ`/`RP`/`NE`/`NH` is present. It builds the deck from
a copy, so `self.cards` is not modified. Decks that already have these cards
(including anything from `fromDeck`) come out unchanged.

Verified: the bare dipole builder now gives 69.06 - j21.01 ohm, VSWR 1.61. The
`.dipole().frequencySweep().radiationPattern().run()` chain from the old index
page works. `fromDeck` of the Yagi deck gives 26.51 + j12.49 ohm, peak gain
10.31 dBi.

If you keep this patch, the "Start with a comment" and "Ask for a run" bullets
in the new `necApi.html` can be dropped.

## 3. `zintVec` was missing (fixed in the 6 Dec wheel)

`load.py` defines `zint()` as a wrapper that calls `zintVec()`, and the
`LD` type 5 branch of `load()` calls it too, but `zintVec` is not defined or
imported anywhere in the package. The Bessel-based internal impedance of a
wire with finite conductivity (NEC's `ZINT`) is therefore absent.

Repro:

```python
from nec81 import NecModel
NecModel().comment('x').commentEnd() \
    .yagi(startTag=1, segmentsPerEl=21, lengths_m=(10.52, 10.06, 9.58),
          positionsX_m=(-2.95, 0.0, 2.65), radius_m=0.012) \
    .geometryEnd(0).copperLoad().frequencySweep(14.0, 14.35, count=8) \
    .feedCenter(tag=2, segments=21).run()
```

Restored in the later wheel; `copperLoad()` then ran and gave a small, plausible loss.

## Documentation notes

- The old `necApi.html` printed VSWR 1.66 for Z = 69.06 - j21.02 ohm. That
  impedance gives 1.61 (the 21.02 was rounding; the solver gives 21.01).
- `NecModel.fromDeck` rejecting free-format decks is fixed in the supplied
  wheel. The GitHub copy I first tested still had it.

## 4. Geometry plot annotation with several sources

`mainsa.py` builds the "Feed / Z in / VSWR" box from `state.zped`, which holds
only the last source's impedance, but labels it with the first source's tag and
segment. For `patch08_dipole_pair_icosahedron.nec` the box said "Tag 1, Seg 11,
42.49 + j20.71 ohm"; that impedance belongs to tag 2 (tag 1 is 6.45 + j113.2).

Fix: with more than one source the box shows the source count and efficiency
only; single-source models are unchanged. Verified on the icosahedron and Yagi
decks.

## 5. `NT`/`TL` networks crash (`mainsa.py` line 1041)

`itmp1 = int(state.ntyp)` converts the whole network-type array to a scalar.
The Fortran reads `NTYP(1)`. Fix: `int(state.ntyp[0])`.

## 6. Network arrays too small (`necState.py`)

`netwk.py` sets `NDIMN, NDIMNP = 100, 101` (matching `NETMX = 100`) and stores
source rows from the top of the arrays (`ndimnp - ntsc - 1`, about 99), but
`cmn`, `rhnt`, `ipnt`, `nteqa`, `ntsca`, `vsrc`, and `rhnx` in `necState.py`
were still sized 30. Fix: size them `NETMX + 1`.

Verified with `tools/decks/tl_dipole.nec`, a dipole fed through a 5 m, 50 ohm
line: input impedance 32.2 + j7.6 ohm. A quick check by hand (a near
quarter-wave line turns 69 - j21 ohm into about 33 + j10 ohm) agrees. Decks
without networks give the same results as before.

## 7. Repeated indices dropped when summing basis functions (`netwk.py`, `cmset.py`)

`cabc()` adds each basis function's A, B, C terms into the segments listed in
`JCO` with `air[jArr] += ...`. NumPy applies a repeated index once, where the
Fortran loop adds every term. A segment whose end is tied to ground lists
itself twice in `JCO` (the ground junction and its own term), so one term was
lost. Only that segment's current was affected, which made a monopole touching
ground 14% too high in impedance and 12% low in first-segment current.

Found with `tools/groundImageTest.py` (a monopole over `GN 1` must equal half a
free-space dipole of twice the length), then located by comparing the port to
the Fortran `SBF`, `TBF`, `TRIO`, `CABC`, and `CONECT`; only `CABC` differed.

Fix: `numpy.add.at` in both loops of `cabc()`, and `numpy.subtract.at` in the
two load fills in `cmset.py` that had the same pattern. Results for a monopole
over `GN 1` now converge to image theory (ratio 1.0065 at 11 segments, 1.0007
at 81). Decks with no ground-connected wire give bit-identical results before
and after. The main matrix fill in `cmset.py` already used `numpy.add.at`.

