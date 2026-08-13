import numpy as np


def as_2d_channels_first(data):
    """
    Convert EEG data to [n_channels, n_samples].

    Accepted input:
        [n_samples]
        [n_channels, n_samples]
    """
    x = np.asarray(data, dtype=float)

    if x.ndim == 1:
        return x[np.newaxis, :]

    if x.ndim != 2:
        raise ValueError("data must be 1D [n_samples] or 2D [n_channels, n_samples].")

    return x


def maybe_transpose_to_channels_first(data, n_channels=None):
    """
    Convert data to [n_channels, n_samples].

    Useful for online input where packets may arrive as [n_samples, n_channels].
    """
    x = np.asarray(data, dtype=float)

    if x.ndim == 1:
        return x[np.newaxis, :]

    if x.ndim != 2:
        raise ValueError("data must be 1D or 2D.")

    if n_channels is not None:
        if x.shape[0] == n_channels:
            return x
        if x.shape[1] == n_channels:
            return x.T
        raise ValueError(f"Expected {n_channels} channels, got shape {x.shape}.")

    # Heuristic: channels are usually fewer than samples.
    if x.shape[0] <= x.shape[1]:
        return x
    return x.T


def aggregate(values, method="mean"):
    values = np.asarray(values, dtype=float)

    if values.ndim == 0:
        return float(values)

    if method == "mean":
        return float(np.nanmean(values))
    if method == "median":
        return float(np.nanmedian(values))
    if method == "first":
        return float(values[0])

    raise ValueError("method must be 'mean', 'median', or 'first'.")


def pick_channel_indices(channel_names, target_names):
    if channel_names is None:
        return []

    name_to_idx = {name: i for i, name in enumerate(channel_names)}
    return [name_to_idx[name] for name in target_names if name in name_to_idx]
