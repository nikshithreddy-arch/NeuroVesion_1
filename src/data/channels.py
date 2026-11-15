"""Channel lists (no MNE dependency, so loaders and the app can import them cheaply)."""

EXPECTED_63_CHANNELS = [
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5",
    "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10",
    "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1", "C5",
    "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6",
    "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6", "F2",
    "AF4", "AF8",
]

# Occipito-parietal set used by NICE / ATM / UBP on THINGS-EEG2.
POSTERIOR_17 = [
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
]

CHANNEL_SETS = {"all": EXPECTED_63_CHANNELS, "posterior17": POSTERIOR_17}
