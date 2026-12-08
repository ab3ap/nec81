# NEC-81 2.2.0: bugs found while building the new web pages

Tested with the supplied wheel `nec81-2.2.0-py3-none-any.whl`, Python 3.12,
matplotlib 3.11.2. Patched files in this folder are drop-in replacements.

| # | Where | Symptom | Status |
|---|-------|---------|--------|
| 1 | `plots3d.py` lines 194, 329, 399, 649 | Any plot run (`--plots3d`, GUI plots) raises `AttributeError: module 'matplotlib.cm' has no attribute 'get_cmap'` | Fixed: `plots3d.py` |
| 2 | `necApi.py` `run()` / `toDeck()` | Builder models fail or silently return zeros unless the caller adds `comment()`, `commentEnd()`, and `execute()` (or an `RP` request) | Fixed: `necApi.py` |
| 3 | `load.py` lines 8 and 114 | `NameError: name 'zintVec' is not defined`. Hits every `LD` type 5 load, including `copperLoad()` | Fixed in the 6 Dec wheel |
| 4 | `mainsa.py` ~line 1120 | Geometry plot annotation with several sources shows the first source's tag/segment but the last source's impedance and VSWR | Fixed: `mainsa.py` |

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

## 5. Repository

At 6 Dec 09:24 the GitHub `main` lacked fixes 1 to 4 and `zintVec`, so a git
install gets the broken code.
