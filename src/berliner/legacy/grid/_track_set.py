import numpy as np
from scipy.optimize import least_squares

from berliner.interpolation import RegularGridInterpolator
from berliner.legacy.interpolate._grid import bisect_interval, grid_index_2d


class TrackSet:
    def __init__(self, track_logm, track_feh, tracks):
        """tracks should be a list of astropy.table.Table instances"""
        # self.tracks = tracks
        self.grid_logm = np.unique(track_logm)
        self.grid_feh = np.unique(track_feh)
        self.flats, self.ind_dict = grid_index_2d(self.grid_logm, self.grid_feh)

        # sort tracks
        print("@TrackSet: sorting tracks ...")
        tracks_sorted = []
        i_tracks = []
        logm_sorted = []
        feh_sorted = []
        for _logm, _feh in self.flats:
            d_track = np.abs(track_logm - _logm) + np.abs(track_feh - _feh)
            i_track = np.argmin(d_track)
            # print(i_track, d_track[i_track])
            i_tracks.append(i_track)
            tracks_sorted.append(tracks[i_track])
            logm_sorted.append(track_logm[i_track])
            feh_sorted.append(track_feh[i_track])

        self.logm = np.array(logm_sorted)
        self.feh = np.array(feh_sorted)
        self.tracks = None
        self.set_tracks(np.array(tracks_sorted))

    def set_tracks(self, tracks):
        self.tracks = tracks

    def interp_tgm(
        self, x=(1.01, 0.01, 213.89), interp_colnames=["log_Teff", "log_g", "_feh"]
    ):
        data = self.interp(x=x, interp_colnames=interp_colnames)
        data[0] = 10 ** data[0]
        return data

    def interps(self, xs, interp_colnames=["log_Teff", "log_g", "_feh"]):
        """interplate tracks at multiple points

        Parameters
        ----------
        xs:
            initial mass, [Fe/H], EEP

        """
        return np.array([self.interp(_x, interp_colnames=interp_colnames) for _x in xs])

    def interp_mma(
        self,
        x=(1.01, 0.01, 213.89),
        interp_colnames=["log_Teff", "log_g", "_feh"],
        eepinit=202,
    ):
        """interplate tracks at a single point

        Parameters
        ----------
        x:
            initial mass, [Fe/H], logAge
        """
        try:
            mres = least_squares(
                cost_lgage, x0=eepinit, method="lm", args=(x, self), xtol=1e-4
            )
        except Exception:
            return np.ones_like(interp_colnames, dtype=float) * np.nan

        if mres.cost > 0.1:
            return np.ones_like(interp_colnames, dtype=float) * np.nan
        else:
            return self.interp(
                x=np.hstack((x[:2], mres.x[0])), interp_colnames=interp_colnames
            )

    def interp(
        self, x=(1.01, 0.01, 213.89), interp_colnames=["log_Teff", "log_g", "_feh"]
    ):
        """interplate tracks at a single point

        Parameters
        ----------
        x:
            initial mass, [Fe/H], EEP
        """
        test_mini, test_feh, test_eep = x

        # convert to log scale
        test_logm = np.log10(test_mini)

        # edges
        e_logm = bisect_interval(edges=self.grid_logm, x=test_logm)
        e_feh = bisect_interval(edges=self.grid_feh, x=test_feh)

        # if out of bounds, return nan
        if e_logm[0] < -1 or e_feh[0] < -1:
            return np.nan * np.zeros(
                (
                    len(
                        interp_colnames,
                    )
                ),
                float,
            )

        # otherwise, find neighbouring tracks
        corner_index = [
            [self.ind_dict[(e_logm[i], e_feh[j])] for j in (0, 1)]
            for i in (0, 1)
        ]

        these_tracks = [
            self.tracks[corner_index[i][j]]
            for i in (0, 1)
            for j in (0, 1)
        ]
        eep_min = np.max([t["_eep"][0] for t in these_tracks])
        eep_max = np.min([t["_eep"][-1] for t in these_tracks])

        if test_eep < eep_min or test_eep > eep_max:
            return np.nan * np.zeros(
                (
                    len(
                        interp_colnames,
                    )
                ),
                float,
            )

        n_col = len(interp_colnames)
        corner_values = np.empty((2, 2, n_col), dtype=float)

        for i_logm in (0, 1):
            for i_feh in (0, 1):
                track = self.tracks[corner_index[i_logm][i_feh]]
                eep = np.asarray(track["_eep"])
                ieep = bisect_interval(eep, x=test_eep)
                if ieep[0] < -1:
                    corner_values[i_logm, i_feh] = np.nan
                    continue
                eep0 = eep[ieep[0]]
                eep1 = eep[ieep[1]]
                if eep1 == eep0:
                    frac = 0.0
                else:
                    frac = (test_eep - eep0) / (eep1 - eep0)
                corner_values[i_logm, i_feh] = [
                    track[interp_colname][ieep[0]] * (1.0 - frac)
                    + track[interp_colname][ieep[1]] * frac
                    for interp_colname in interp_colnames
                ]

        # Bilinear interpolation across the surrounding tracks is delegated to
        # the current berliner.interpolation implementation.
        interpolator = RegularGridInterpolator(
            (
                self.grid_logm[[e_logm[0], e_logm[1]]],
                self.grid_feh[[e_feh[0], e_feh[1]]],
            ),
            corner_values,
            bounds_error=False,
            fill_value=np.nan,
        )
        return interpolator(np.array([test_logm, test_feh]))

    def get_a_track(self, logm, feh):
        """return the closest isochrone"""
        d_track = np.abs(self.logm - logm) + np.abs(self.feh - feh)
        i_track = np.argmin(d_track)
        return self.tracks[i_track]


def cost_lgage(eep, mma, ts):
    mme = np.hstack((mma[:2], eep))
    _lgage_interp = ts.interp(mme, interp_colnames=["_lgage"])
    return np.sum(np.abs(_lgage_interp - mma[2]))
