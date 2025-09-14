# src/utils_cv.py
import numpy as np

def expanding_time_splits(n_samples, n_splits=3, test_size=12, gap=0):
    """
    Yields (train_idx, test_idx) pairs for expanding window CV.
    n_samples: total time points (weeks)
    test_size: number of weeks in each test fold
    gap: optional gap (in weeks) between train and test to avoid leakage
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >=1")
    step = (n_samples - test_size) // n_splits
    for i in range(n_splits):
        train_end = step * (i+1)
        test_start = train_end + gap
        test_end = test_start + test_size
        if test_end > n_samples:
            test_end = n_samples
            test_start = n_samples - test_size
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        yield train_idx, test_idx
