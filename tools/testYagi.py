#!/usr/bin/env python

import numpy as np
from nec81 import NecModel


def testYagiSweep():
    model=(
        NecModel()
        .comment('3-element 20m Yagi-Uda programmatic example')
        .commentEnd()
        .yagi(
            startTag=1,
            segmentsPerEl=21,
            lengths_m=(10.52, 10.06, 9.58),
            positionsX_m=(-2.95, 0.0, 2.65),
            radius_m=0.012,
        )
        .geometryEnd(groundFlag=0)
        .copperLoad()
        .frequencySweep(start_MHz=14.0, stop_MHz=14.35, count=8)
        .feedCenter(tag=2, segments=21, real_V=1, imag_V=0)
        .nearElectricField(
            coords=0, countX=5, countY=1, countZ=1,
            startX_m=5.0, startY_m=0, startZ_m=0,
            stepX_m=2.0, stepY_m=0, stepZ_m=0,
        )
        .radiationPattern(
            mode=0, thetaCount=19, phiCount=37, flags=1000,
            startTheta_deg=0, startPhi_deg=0,
            thetaStep_deg=10, phiStep_deg=10,
        )
    )

    res=model.run()

    print('Frequencies (MHz):', res.frequencies_MHz)
    print('Feedpoint Z (Ohm):', np.round(res.impedances_Ohm, 2))
    print('VSWR (50 Ohm):', np.round(res.vswr(50), 2))
    print('Resonant Freq (MHz):', round(res.resonantFrequency_MHz(), 4))
    print('Peak Gain (dBi):', np.round(res.peakGain_dBi(), 2))
    print('Efficiency (%):', np.round(100*res.efficiency(), 1))
    print('Currents matrix shape:', res.currents_A.shape)
    print('Near E matrix shape:', res.nearE_Vpm.shape)


if __name__ == '__main__':
    testYagiSweep()

