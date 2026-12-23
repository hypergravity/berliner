from astropy.table import Table


def load_track(fp: str) -> Table:
    """Load PARSEC 1.2s track."""
    return Table.read(fp, format="ascii.fast_basic")
