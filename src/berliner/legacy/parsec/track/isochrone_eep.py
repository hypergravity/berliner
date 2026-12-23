"""
Mimic Primary EEPs for isochrones.
"""
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from typing import Iterable, Optional
from astropy.table import Table
from collections import OrderedDict


import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from typing import Iterable, Optional
from astropy.table import Table
from collections import OrderedDict

isochrone = c.get_one_isochrone(
    logage=10,  # log age
    z=0.0152,  # if [M/H] is not set, z is used
    mh=None,  # [M/H]
    photsys_file="2mass_spitzer",  # photometric system
)

print(np.unique(isochrone["label"]))
isochrone.show_in_browser()
# fig, ax = plt.subplots(1, 1, figsize=(6, 5))
ax.plot(isochrone["logTe"], isochrone["logL"], lw=2)


class ParsecIsochroneEEP:
    def __init__(self):
        self.EEPs = {}  # so far not used

    @staticmethod
    def get_EEPs_young(isochrone: Table):
        idx_PreMS = ParsecIsochroneEEP.get_label_last_idx(isochrone, 0)
        idx_ZAMS = ParsecIsochroneEEP.get_label_last_idx(isochrone, 0)
        idx_IAMS = ParsecIsochroneEEP.get_IAMS_EEP(isochrone, idx_ZAMS=idx_ZAMS)
        idx_TAMS = ParsecIsochroneEEP.get_TAMS_EEP(isochrone, idx_IAMS=idx_IAMS)
        idx_RGBTip = ParsecIsochroneEEP.get_RGBTip_EEP(isochrone, idx_TAMS=idx_TAMS)
        idx_ZAHB = ParsecIsochroneEEP.get_ZAHB_EEP(isochrone, idx_RGBTip=idx_RGBTip)
        idx_TAHB = ParsecIsochroneEEP.get_TAHB_EEP(isochrone, idx_ZAHB=idx_ZAHB)
        idx_TPAGB = ParsecIsochroneEEP.get_TPAGB_EEP(isochrone, idx_TAHB=idx_TAHB)
        idx_PostAGB = ParsecIsochroneEEP.get_PostAGB_EEP(isochrone, idx_TPAGB=idx_TPAGB)
        idx_WDCS = ParsecIsochroneEEP.get_WDCS_EEP(isochrone, idx_PostAGB=idx_PostAGB)
        return dict(
            idx_PreMS=idx_PreMS,
            idx_ZAMS=idx_ZAMS,
            idx_IAMS=idx_IAMS,
            idx_TAMS=idx_TAMS,
            idx_RGBTip=idx_RGBTip,
            idx_ZAHB=idx_ZAHB,
            idx_TAHB=idx_TAHB,
            idx_TPAGB=idx_TPAGB,
            idx_PostAGB=idx_PostAGB,
            idx_WDCS=idx_WDCS,
        )

    @staticmethod
    def get_label_last_idx(isochrone: Table, label: int = 0) -> int:
        idx_label = np.where(isochrone["label"] == label)[0]
        if len(idx_label) > 0:
            return idx_label[-1]
        return -1


from berliner.legacy import CMD
import matplotlib.pyplot as plt

# initialize it
c = CMD()

# Example 1: download one isochrone
isoc9 = c.get_one_isochrone(
    logage=10.0,  # log age
    z=0.0152,  # if [M/H] is not set, z is used
    mh=None,  # [M/H]
    photsys_file="2mass_spitzer",  # photometric system
)
isoc8 = c.get_one_isochrone(
    logage=8.950,  # log age
    z=0.0152,  # if [M/H] is not set, z is used
    mh=None,  # [M/H]
    photsys_file="2mass_spitzer",  # photometric system
)
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
ax.plot(isoc9["logTe"], isoc9["logL"], lw=2)
ax.scatter(isoc9["logTe"], isoc9["logL"], s=5, c=isoc9["label"], cmap=plt.cm.jet)
for i in range(len(isoc9)):
    ax.text(isoc9["logTe"][i], isoc9["logL"][i], isoc9["label"][i])

ax.plot(isoc8["logTe"], isoc8["logL"], lw=2)
ax.scatter(isoc8["logTe"], isoc8["logL"], s=5, c=isoc8["label"], cmap=plt.cm.jet)
for i in range(len(isoc8)):
    ax.text(isoc8["logTe"][i], isoc8["logL"][i], isoc8["label"][i])
