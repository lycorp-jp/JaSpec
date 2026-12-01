# Reduced package initializer for JaSpec-LID. The upstream file imports more
# modules than this copy includes, so only the modules kept here are imported.
from .generated import LIDSyntheticDataset
from .lid import LIDDataset
