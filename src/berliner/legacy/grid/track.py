"""
Minimal columns
---------------

-

"""
from astropy.table import Table


class Track(Table):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @staticmethod
    def load(self, filepath: str, model="parsec"):
        return Track()
