#!/usr/bin/env python

import numpy as np
from nec81 import NecModel


def testDipoleSweep():
    model=(
        NecModel()
        .comment('20m half-wave dipole API verification')
        .commentEnd()
        .wire(1, 21, 0, -5.05, 0, 0, 5.05, 0, 0.001)
        .geometryEnd(groundFlag=0)
        .frequency(stepType=0, count=3, start_MHz=14.0, step_MHzOrRatio=0.15)
        .excitation(exType=0, tag=1, segment=11, real_V=1, imag_V=0)
        .nearElectricField(
            coords=0, countX=3, countY=1, countZ=1,
            startX_m=1, startY_m=0, startZ_m=0,
            stepX_m=1, stepY_m=0, stepZ_m=0,
        )
        .radiationPattern(
            mode=0, thetaCount=19, phiCount=4, flags=1000,
            startTheta_deg=0, startPhi_deg=0,
            thetaStep_deg=10, phiStep_deg=90,
        )
    )

    res=model.run()

    print('Frequencies (MHz):', res.frequencies_MHz)
    print('Impedances (Ohm):', np.round(res.impedances_Ohm, 2))
    print('Radiated Power (W):', np.round(res.radiatedPower_W, 4))
    print('Currents shape:', res.currents_A.shape)
    print('Segment centers shape:', res.segmentCenters_m.shape)
    print('Gain grid shape:', res.gain_dBi.shape)
    print('Peak gain per freq (dBi):', np.round(np.max(res.gain_dBi, axis=1), 2))
    print('Near coords shape:', res.nearCoords_m.shape)
    print('Near E shape:', res.nearE_Vpm.shape)
    print('Near E @ 14.15 MHz (V/m):', np.round(res.nearE_Vpm[1], 3))

    deckText=model.toDeck()
    reloaded=NecModel.fromDeck(deckText)
    res2=reloaded.run()
    assert np.allclose(res.impedances_Ohm, res2.impedances_Ohm)
    assert np.allclose(res.gain_dBi, res2.gain_dBi)
    assert np.allclose(res.nearE_Vpm, res2.nearE_Vpm)
    print('fromDeck() round-trip check: OK')


if __name__ == '__main__':
    testDipoleSweep()

