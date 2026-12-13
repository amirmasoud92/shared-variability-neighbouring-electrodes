"""Helpers of the BrainGate data release code (Hahn et al. 2026), copied without change of behaviour.

Used here: block normalisation of SBP and threshold-crossing features, selection of an array's channels, the
participant-specific far distance and the far-distance trial mask (cursor-to-target distance 40 ms after trial
onset).

Copyright (c) 2026 nptl-stanford. Distributed under the MIT License:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import numpy as np

# far distances are participant specific and reflect cursor-coordinate scales
DECODING_FAR_DISTANCE_BY_PARTICIPANT = {
    "T2": 0.2,
    "T3": 0.2,
    "T5": 160.0,
    "T6": 160.0,
    "T7": 0.2,
    "T8": 5.6,
    "T9": 0.2,
    "T10": 0.2,
    "T11": 0.2,
}
DECODING_FAR_DISTANCE_BY_SESSION = {
    "T5_day_2107": 0.4,
    "T5_day_2126": 0.4,
    "T5_day_2133": 0.4,
    "T5_day_2149": 0.4,
    "T5_day_2595": 0.4,
    "T5_day_2609": 0.4,
    "T5_day_2637": 0.4,
    "T5_day_2667": 0.4,
}
FAR_DISTANCE_REFERENCE_TIME = 0.04


def normalize_sbp(raw_sbp, block_epochs, max_normalized_sbp=100.0):
    """Median-centre each channel within each block, divide by its session-wide robust SD."""
    normalized = np.asarray(raw_sbp, dtype=float).copy()
    block_epochs = np.asarray(block_epochs, dtype=int)
    for start, stop in block_epochs:
        block_sbp = normalized[start:stop]
        block_median_sbp = np.median(block_sbp, axis=0)
        normalized[start:stop] = block_sbp - block_median_sbp
    session_median = np.median(normalized, axis=0)
    robust_sd = 1.4826 * np.median(np.abs(normalized - session_median), axis=0)
    valid_scale = np.isfinite(robust_sd) & (robust_sd > 0)
    normalized[:, valid_scale] /= robust_sd[valid_scale]
    normalized[:, ~valid_scale] = 0.0
    normalized[normalized > max_normalized_sbp] = 0.0
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized


def normalize_tx(raw_tx, block_epochs):
    """Mean-centre threshold-crossing features within blocks."""
    normalized = np.asarray(raw_tx, dtype=float).copy()
    for start, stop in np.asarray(block_epochs, dtype=int):
        block_tx = normalized[int(start): int(stop)]
        block_tx = block_tx - np.mean(block_tx, axis=0)
        block_tx[~np.isfinite(block_tx)] = 0.0
        normalized[int(start): int(stop)] = block_tx
    return normalized


def array_channel_indices(electrodes, array_name):
    electrode_arrays = np.asarray(electrodes["array"]).astype(str)
    if str(array_name).lower() == "combined":
        return np.arange(electrode_arrays.size, dtype=int)
    return np.where(np.char.lower(electrode_arrays) == str(array_name).lower())[0]


def blockwise_normalize_features(session_data, array_name, feature_set):
    """Select one feature ('sbp' or 'tx_*') of an array and normalise it block-wise."""
    neural = session_data["neural"]
    channel_indices = array_channel_indices(session_data["electrodes"], array_name)
    block_epochs = np.column_stack(
        [session_data["blocks"]["sample_start_index"], session_data["blocks"]["sample_end_index"]]
    ).astype(int)
    raw_features = np.asarray(neural[str(feature_set)], dtype=float)[:, channel_indices]
    if feature_set == "sbp":
        return normalize_sbp(raw_features, block_epochs)
    if str(feature_set).startswith("tx_"):
        return normalize_tx(raw_features, block_epochs)
    raise ValueError("feature_set must be 'sbp' or a 'tx_*' neural field")


def resolve_decoding_far_distance(participant_id, session_id=None):
    if session_id in DECODING_FAR_DISTANCE_BY_SESSION:
        return DECODING_FAR_DISTANCE_BY_SESSION[session_id]
    return DECODING_FAR_DISTANCE_BY_PARTICIPANT[str(participant_id).upper()]


def duration_to_samples(duration, bin_size):
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive")
    return int(round(float(duration) / float(bin_size)))


def far_distance_epoch_mask(position_error, epochs, *, bin_size, far_distance=None,
                            reference_time=FAR_DISTANCE_REFERENCE_TIME):
    """Trials whose cursor-to-target distance at the reference time exceeds the far distance."""
    position_error = np.asarray(position_error, dtype=float)
    epochs = np.asarray(epochs, dtype=int)
    if epochs.ndim != 2 or epochs.shape[1] != 2:
        raise ValueError("epochs must have shape (n_epochs, 2)")
    if far_distance is None:
        return np.ones(len(epochs), dtype=bool)
    if not np.isfinite(far_distance) or far_distance < 0:
        raise ValueError("far_distance must be finite and nonnegative")
    reference_offset = max(1, duration_to_samples(reference_time, bin_size))
    reference_indices = epochs[:, 0] + reference_offset
    reference_valid = (
        (reference_indices >= 0)
        & (reference_indices < epochs[:, 1])
        & (reference_indices < position_error.shape[0])
    )
    keep = np.zeros(len(epochs), dtype=bool)
    valid_indices = reference_indices[reference_valid]
    valid_error = position_error[valid_indices, :]
    keep[reference_valid] = np.all(np.isfinite(valid_error), axis=1) & (
        np.linalg.norm(valid_error, axis=1) > far_distance
    )
    return keep
