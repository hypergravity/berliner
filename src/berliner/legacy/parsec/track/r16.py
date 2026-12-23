import matplotlib.pyplot as plt
from astropy.table import Table


def load_track(fp: str) -> Table:
    """Load R16 track."""
    return Table.read(fp, format="ascii.commented_header")


if __name__ == "__main__":
    thb = load_track(
        "/Users/cham/PycharmProjects/berliner/exdata/R16/releasev2/Z0.001Y0.25/match_Z0.001Y0.25OUTA1.74_F7_M1.500.HB.dat"
    )

    t = load_track(
        "/Users/cham/PycharmProjects/berliner/exdata/R16/releasev2/Z0.001Y0.25/match_Z0.001Y0.25OUTA1.74_F7_M001.500.dat"
    )

    fig, ax = plt.subplots(1, 1)
    ax.plot(t["logTe"], t["logg"])
    ax.plot(thb["logTe"], thb["logg"])
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("logTe")
    ax.set_ylabel("logg")

    import glob
    import os

    fl = glob.glob(
        "/Users/cham/PycharmProjects/berliner/exdata/R16/releasev2/Z0.001Y0.25/*.dat"
    )
    fl.sort()
    for f in fl:
        _t = load_track(f)
        print(f"{os.path.basename(f)} : {len(_t)}")
