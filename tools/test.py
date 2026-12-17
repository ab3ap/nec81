#!/usr/bin/env python

import numpy as np
from nec81 import NecModel

res=(
    NecModel()
    .comment('20m dipole quick sweep')
    .commentEnd()
    .dipole(tag=1, segments=21, length_m=10.1, radius_m=0.001)
    .geometryEnd(groundFlag=0)
    .frequencySweep(14.0, 14.3, count=7)
    .feedCenter(tag=1, segments=21)
    .radiationPattern(0, 19, 4, 1000, 0, 0, 10, 90)
    .run()
)

print('VSWR (50 Ohm):', np.round(res.vswr(50), 2))
print('Return Loss (dB):', np.round(res.returnLoss_dB(50), 2))
print('Peak Gain (dBi):', np.round(res.peakGain_dBi(), 2))

