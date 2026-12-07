from dataclasses import dataclass, field
import io
import numpy as np


@dataclass
class NecCard:
    code: str
    params: tuple=field(default_factory=tuple)
    text: str=''

    def formatLine(self):
        if self.code in ('CM', 'CE'):
            return f'{self.code} {self.text}'.rstrip()
        if not self.params:
            return self.code
        geoCodes=(
            'GW', 'GC', 'GA', 'GH', 'SP', 'SC',
            'SM', 'GM', 'GR', 'GS', 'GX', 'GE',
        )
        if self.code in geoCodes:
            p=list(self.params) + [0]*(9 - len(self.params))
            ints=f'{int(p[0]):3d}{int(p[1]):5d}'
            flts=''.join(f'{float(v):10.4g}' for v in p[2:9])
            return f'{self.code:2s}{ints}{flts}'.rstrip()
        p=list(self.params) + [0]*(10 - len(self.params))
        ints=''.join(
            f'{int(v):{w}d}' for v, w in zip(p[:4], (3, 5, 5, 5))
        )
        flts=''.join(f'{float(v):10.4g}' for v in p[4:10])
        return f'{self.code:2s}{ints}{flts}'.rstrip()

@dataclass
class NecResults:
    frequencies_MHz: np.ndarray=None
    impedances_Ohm: np.ndarray=None
    admittances_S: np.ndarray=None
    currents_A: np.ndarray=None
    segmentCenters_m: np.ndarray=None
    segmentLengths_m: np.ndarray=None
    segmentRadii_m: np.ndarray=None
    inputPower_W: np.ndarray=None
    networkLoss_W: np.ndarray=None
    radiatedPower_W: np.ndarray=None
    gain_dBi: np.ndarray=None
    theta_deg: np.ndarray=None
    phi_deg: np.ndarray=None
    nearE_Vpm: np.ndarray=None
    nearH_Apm: np.ndarray=None
    reportText: str=''
    state: object=None
    nearCoords_m: np.ndarray=None

    def reflectionCoeff(self, z0_Ohm=50):
        z0=complex(z0_Ohm)
        return (self.impedances_Ohm - z0)/(self.impedances_Ohm + z0)

    def vswr(self, z0_Ohm=50):
        gamma=np.abs(self.reflectionCoeff(z0_Ohm))
        gamma=np.clip(gamma, 0, 1 - 1e-12)
        return (1 + gamma)/(1 - gamma)

    def returnLoss_dB(self, z0_Ohm=50):
        gamma=np.maximum(np.abs(self.reflectionCoeff(z0_Ohm)), 1e-15)
        return -20*np.log10(gamma)

    def peakGain_dBi(self):
        if self.gain_dBi is None:
            return None
        return np.max(self.gain_dBi, axis=1)

    def efficiency(self):
        return np.where(
            self.inputPower_W > 0,
            self.radiatedPower_W/self.inputPower_W,
            0,
        )

    def resonantFrequency_MHz(self):
        x=np.imag(self.impedances_Ohm)
        if len(x) < 2:
            return float(self.frequencies_MHz[0])
        crossings=np.where(np.diff(np.signbit(x)))[0]
        if len(crossings) > 0:
            i=int(crossings[0])
            f0, f1=self.frequencies_MHz[i], self.frequencies_MHz[i + 1]
            x0, x1=x[i], x[i + 1]
            return float(f0 - x0*(f1 - f0)/(x1 - x0))
        idx=int(np.argmin(np.abs(x)))
        return float(self.frequencies_MHz[idx])

class NecModel:

    # Model Builder & Primary Geometry Cards

    def __init__(self):
        self.cards=list()

    def _add(self, code, *params, text=''):
        self.cards.append(NecCard(code=code, params=params, text=text))
        return self

    def comment(self, text=''):
        return self._add('CM', text=text)

    def commentEnd(self, text=''):
        return self._add('CE', text=text)

    def wire(
        self, tag, segments, x1_m, y1_m, z1_m, x2_m, y2_m, z2_m, radius_m
    ):
        return self._add(
            'GW', tag, segments, x1_m, y1_m, z1_m, x2_m, y2_m, z2_m, radius_m
        )

    def wireTaper(self, segLenRatio, startRadius_m, endRadius_m):
        return self._add('GC', 0, 0, segLenRatio, startRadius_m, endRadius_m)

    def arc(self, tag, segments, radius_m, start_deg, end_deg, wireRadius_m):
        return self._add(
            'GA', tag, segments, radius_m, start_deg, end_deg, wireRadius_m
        )

    def helix(
        self, tag, segments, turnSpacing_m, length_m, startRx_m,
        startRy_m, endRx_m, endRy_m, wireRadius_m
    ):
        return self._add(
            'GH', tag, segments, turnSpacing_m, length_m,
            startRx_m, startRy_m, endRx_m, endRy_m, wireRadius_m
        )

    def surfacePatch(
        self, tag, shape, x1_m, y1_m, z1_m, x2OrTheta, y2OrPhi, z2_m
    ):
        return self._add(
            'SP', tag, shape, x1_m, y1_m, z1_m, x2OrTheta, y2OrPhi, z2_m
        )

    def patchContinuation(self, shape, x3_m, y3_m, z3_m, x4_m, y4_m, z4_m):
        return self._add('SC', 0, shape, x3_m, y3_m, z3_m, x4_m, y4_m, z4_m)

    def multiplePatches(
        self, countX, countY, x1_m, y1_m, z1_m, x2_m, y2_m, z2_m
    ):
        return self._add(
            'SM', countX, countY, x1_m, y1_m, z1_m, x2_m, y2_m, z2_m
        )

    # Transforms, Ground, Excitations, and Networks

    def move(
        self, tagInc, copies, rotX_deg, rotY_deg, rotZ_deg,
        transX_m, transY_m, transZ_m, startTag=0
    ):
        return self._add(
            'GM', tagInc, copies, rotX_deg, rotY_deg, rotZ_deg,
            transX_m, transY_m, transZ_m, startTag
        )

    def rotate(self, tagInc, copies):
        return self._add('GR', tagInc, copies)

    def scale(self, conversion, factor):
        return self._add('GS', conversion, 0, factor)

    def reflect(self, tagInc, axes):
        return self._add('GX', tagInc, axes)

    def geometryEnd(self, groundFlag=0, plotFlag=0):
        return self._add('GE', groundFlag, plotFlag)

    def frequency(
        self, stepType, count, start_MHz, step_MHzOrRatio=0
    ):
        return self._add('FR', stepType, count, 0, 0, start_MHz, step_MHzOrRatio)

    def excitation(
        self, exType, tag, segment, flags=0, real_V=1, imag_V=0, *extra
    ):
        return self._add(
            'EX', exType, tag, segment, flags, real_V, imag_V, *extra
        )

    def ground(
        self, gndType, radials=0, relPerm=1, cond_Spm=0,
        radialLen_m=0, radialRad_m=0
    ):
        return self._add(
            'GN', gndType, radials, 0, 0, relPerm, cond_Spm,
            radialLen_m, radialRad_m
        )

    def load(
        self, loadType, tag, fromSeg, throughSeg,
        res_Ohm=0, ind_H=0, cap_F=0
    ):
        return self._add(
            'LD', loadType, tag, fromSeg, throughSeg, res_Ohm, ind_H, cap_F
        )

    def network(
        self, tag1, seg1, tag2, seg2,
        y11Re_S, y11Im_S, y12Re_S, y12Im_S, y22Re_S, y22Im_S
    ):
        return self._add(
            'NT', tag1, seg1, tag2, seg2,
            y11Re_S, y11Im_S, y12Re_S, y12Im_S, y22Re_S, y22Im_S
        )

    def transmissionLine(
        self, tag1, seg1, tag2, seg2, z0_Ohm, length_m=0,
        y1Re_S=0, y1Im_S=0, y2Re_S=0, y2Im_S=0
    ):
        return self._add(
            'TL', tag1, seg1, tag2, seg2, z0_Ohm, length_m,
            y1Re_S, y1Im_S, y2Re_S, y2Im_S
        )

    def extendedKernel(self, option=0):
        return self._add('EK', option)

    def interactionRange(self, range_wl):
        return self._add('KH', 0, 0, 0, 0, range_wl)

    # Field Requests, Serialization, and Solver Execution

    def nearElectricField(
        self, coords, countX, countY, countZ,
        startX_m, startY_m, startZ_m, stepX_m, stepY_m, stepZ_m
    ):
        return self._add(
            'NE', coords, countX, countY, countZ,
            startX_m, startY_m, startZ_m, stepX_m, stepY_m, stepZ_m
        )

    def nearMagneticField(
        self, coords, countX, countY, countZ,
        startX_m, startY_m, startZ_m, stepX_m, stepY_m, stepZ_m
    ):
        return self._add(
            'NH', coords, countX, countY, countZ,
            startX_m, startY_m, startZ_m, stepX_m, stepY_m, stepZ_m
        )

    def radiationPattern(
        self, mode, thetaCount, phiCount, flags,
        startTheta_deg, startPhi_deg, thetaStep_deg, phiStep_deg,
        range_m=0, norm_dB=0
    ):
        return self._add(
            'RP', mode, thetaCount, phiCount, flags,
            startTheta_deg, startPhi_deg, thetaStep_deg, phiStep_deg,
            range_m, norm_dB
        )

    def execute(self, option=0):
        return self._add('XQ', option)

    def frequencySweep(self, start_MHz, stop_MHz, count, stepType=0):
        if count <= 1:
            return self.frequency(stepType, 1, start_MHz, 0)
        if stepType == 1:
            step=(stop_MHz/start_MHz)**(1/(count - 1))
        else:
            step=(stop_MHz - start_MHz)/(count - 1)
        return self.frequency(stepType, count, start_MHz, step)

    def dipole(
        self, tag, segments, length_m, radius_m, height_m=0, axis='y'
    ):
        half=0.5*length_m
        if axis.lower() == 'x':
            return self.wire(
                tag, segments, -half, 0, height_m, half, 0, height_m, radius_m
            )
        if axis.lower() == 'z':
            return self.wire(
                tag, segments, 0, 0, height_m - half,
                0, 0, height_m + half, radius_m,
            )
        return self.wire(
            tag, segments, 0, -half, height_m, 0, half, height_m, radius_m
        )

    def feedCenter(self, tag, segments, real_V=1, imag_V=0):
        mid=(int(segments) + 1)//2
        return self.excitation(0, tag, mid, 0, real_V, imag_V)

    def radialGroundScreen(
        self, count, length_m, radius_m, relPerm=13, cond_Spm=0.005
    ):
        return self.ground(
            gndType=0, radials=count, relPerm=relPerm, cond_Spm=cond_Spm,
            radialLen_m=length_m, radialRad_m=radius_m,
        )

    def vertical(
        self, tag, segments, height_m, radius_m, baseZ_m=0
    ):
        return self.wire(
            tag, segments, 0, 0, baseZ_m, 0, 0, baseZ_m + height_m, radius_m
        )

    def yagi(
        self, startTag, segmentsPerEl, lengths_m, positionsX_m,
        radius_m, height_m=0
    ):
        for idx, (elen, xpos) in enumerate(zip(lengths_m, positionsX_m)):
            half=0.5*elen
            self.wire(
                startTag + idx, segmentsPerEl,
                xpos, -half, height_m, xpos, half, height_m, radius_m,
            )
        return self

    def copperLoad(self, tag=0, fromSeg=0, throughSeg=0):
        return self.load(
            loadType=5, tag=tag, fromSeg=fromSeg, throughSeg=throughSeg,
            res_Ohm=5.8e7,
        )

    @classmethod
    def fromDeck(cls, source):
        from pathlib import Path
        from nec81.mainsa import parse_nec_card

        geoCodes=(
            'GW', 'GC', 'GA', 'GH', 'SP', 'SC',
            'SM', 'GM', 'GR', 'GS', 'GX', 'GE',
        )
        if isinstance(source, Path) or (
            isinstance(source, str) and '\n' not in source
            and Path(source).is_file()
        ):
            deckText=Path(source).read_text(encoding='utf-8')
        else:
            deckText=str(source)

        model=cls()
        inComments=True
        for rawLine in deckText.splitlines():
            line=rawLine.rstrip('\r\n')
            if not line.strip():
                continue
            code=line[:2].strip().upper()
            if inComments and code in ('CM', 'CE'):
                model._add(code, text=line[2:].strip())
                if code == 'CE':
                    inComments=False
                continue
            inComments=False
            if code == 'EN':
                model._add('EN')
                break
            if code in geoCodes:
                rest=line[2:].strip()
                if ',' in rest or '\t' in rest:
                    toks=rest.replace(',', ' ').split()
                    i1=int(float(toks[0])) if len(toks) > 0 else 0
                    i2=int(float(toks[1])) if len(toks) > 1 else 0
                    flts=[
                        float(
                            toks[2 + k].replace('D', 'E').replace('d', 'e')
                        ) if (2 + k) < len(toks) else 0
                        for k in range(7)
                    ]
                else:
                    pad=line.ljust(80)
                    try:
                        i1=int(float(pad[2:5].strip() or 0))
                        i2=int(float(pad[5:10].strip() or 0))
                        flts=[
                            float(
                                (pad[10 + k*10:20 + k*10].strip() or '0')
                                .replace('D', 'E').replace('d', 'e')
                            )
                            for k in range(7)
                        ]
                    except ValueError:
                        toks=rest.split()
                        i1=int(float(toks[0])) if len(toks) > 0 else 0
                        i2=int(float(toks[1])) if len(toks) > 1 else 0
                        flts=[
                            float(
                                toks[2 + k].replace('D', 'E').replace('d', 'e')
                            ) if (2 + k) < len(toks) else 0
                            for k in range(7)
                        ]
                vals=[i1, i2] + flts
                while vals and vals[-1] == 0:
                    vals.pop()
                model._add(code, *vals)
                continue
            parsed=parse_nec_card(line)
            vals=list(parsed[1:])
            while vals and vals[-1] == 0:
                vals.pop()
            model._add(parsed[0], *vals)
        return model

    def toDeck(self):
        cards=list(self.cards)
        codes=list(c.code for c in cards)
        # NEC needs a comment block first; supply one if missing.
        if 'CE' not in codes:
            cards=[NecCard(code='CM', text='NEC-81 API'),
                   NecCard(code='CE')] + cards
        # Nothing is solved without XQ, RP, NE, or NH; supply XQ if missing.
        if not any(c.code in ('XQ', 'RP', 'NE', 'NH') for c in cards):
            if cards and cards[-1].code == 'EN':
                cards=cards[:-1] + [NecCard(code='XQ', params=(0,)),
                                    cards[-1]]
            else:
                cards.append(NecCard(code='XQ', params=(0,)))
        lines=list(c.formatLine() for c in cards)
        if not cards or cards[-1].code != 'EN':
            lines.append('EN')
        return '\n'.join(lines) + '\n'

    def run(self):
        from nec81.necState import NECState
        from nec81.mainsa import runNec

        state=NECState()
        state.apiRecords=list()
        deckStream=io.StringIO(self.toDeck())
        reportStream=io.StringIO()
        runNec(inputStream=deckStream, outputStream=reportStream, state=state)

        nSeg=int(state.n)
        xArr=np.asarray(getattr(state, 'x', np.zeros(nSeg)), dtype=float)
        yArr=np.asarray(getattr(state, 'y', np.zeros(nSeg)), dtype=float)
        zArr=np.asarray(getattr(state, 'z', np.zeros(nSeg)), dtype=float)
        segCenters=np.column_stack((
            xArr[:nSeg],
            yArr[:nSeg],
            zArr[:nSeg],
        ))

        curArr=np.asarray(
            getattr(state, 'cur', np.zeros(nSeg, dtype=complex)),
            dtype=complex,
        )[:nSeg]

        recs=state.apiRecords
        if recs:
            freqs=np.array(list(r.get('fmhz', 0) for r in recs), dtype=float)
            zIn=np.array(list(r.get('zped', 0j) for r in recs), dtype=complex)
            pIn=np.array(list(r.get('pin', 0) for r in recs), dtype=float)
            pLoss=np.array(list(r.get('pnls', 0) for r in recs), dtype=float)
            pStruct=np.array(
                list(r.get('ploss', 0) for r in recs), dtype=float
            )
            pRad=pIn - pLoss - pStruct
            curHist=np.array(list(r.get('cur', curArr) for r in recs))
        else:
            freqs=np.array((float(state.fmhz),), dtype=float)
            zIn=np.array((complex(state.zped),), dtype=complex)
            pIn=np.array((float(state.pin),), dtype=float)
            pLoss=np.array((float(state.pnls),), dtype=float)
            pRad=pIn - pLoss - float(state.ploss)
            curHist=curArr.reshape((1, nSeg))

        yIn=np.where(np.abs(zIn) > 0, 1/zIn, 0j)
        siArr=np.asarray(getattr(state, 'si', np.zeros(nSeg)), dtype=float)
        biArr=np.asarray(getattr(state, 'bi', np.zeros(nSeg)), dtype=float)

        nearCoords=None
        nearE=None
        nearH=None
        if recs:
            for r in recs:
                if 'nearCoords' in r and nearCoords is None:
                    nearCoords=r.get('nearCoords')
            if any('nearE' in r for r in recs):
                nearE=np.array(
                    list(r.get('nearE') for r in recs if 'nearE' in r),
                    dtype=complex,
                )
            if any('nearH' in r for r in recs):
                nearH=np.array(
                    list(r.get('nearH') for r in recs if 'nearH' in r),
                    dtype=complex,
                )

        gainArr=None
        thetaArr=None
        phiArr=None
        if recs and 'pattern' in recs[0]:
            patList=list(
                r.get('pattern') for r in recs if 'pattern' in r
            )
            if patList:
                firstPat=patList[0]
                thetaArr=firstPat[:, 0]
                phiArr=firstPat[:, 1]
                gainArr=np.array(
                    list(p[:, 2] for p in patList),
                    dtype=float,
                )

        return NecResults(
            frequencies_MHz=freqs,
            impedances_Ohm=zIn,
            admittances_S=yIn,
            currents_A=curHist,
            segmentCenters_m=segCenters,
            segmentLengths_m=siArr[:nSeg],
            segmentRadii_m=biArr[:nSeg],
            inputPower_W=pIn,
            networkLoss_W=pLoss,
            radiatedPower_W=pRad,
            gain_dBi=gainArr,
            theta_deg=thetaArr,
            phi_deg=phiArr,
            nearE_Vpm=nearE,
            nearH_Apm=nearH,
            nearCoords_m=nearCoords,
            reportText=reportStream.getvalue(),
            state=state,
        )

