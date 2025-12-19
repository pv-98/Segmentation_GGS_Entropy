import numpy as np
from antropy import sample_entropy


class FeatureComparator:
    """
    Compare Trip_1 baseline features with segmented features from Trip_4 and Trip_5.
    """

    def __init__(self, win_sec=10, step_sec=5):
        self.win_sec = win_sec
        self.step_sec = step_sec

    # -----------------------------------------------------------
    # Utility: safe normalization
    # -----------------------------------------------------------
    def _safe_zscore(self, X, eps=1e-8):
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)

        std[std < eps] = 1.0  # avoid divide-by-zero
        X = (X - mean) / std

        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # -----------------------------------------------------------
    # Trip_1 baseline features
    # -----------------------------------------------------------
    def extract_trip1_features(self, signal, fs, modality=None):
        win = int(self.win_sec * fs)
        step = int(self.step_sec * fs)

        feats = []

        for start in range(0, len(signal) - win, step):
            seg = signal[start:start + win]

            mean_val = np.mean(seg)
            std_val = np.std(seg)

            if std_val < 1e-8 or len(seg) < 10:
                sampEn = np.nan
            else:
                try:
                    sampEn = sample_entropy(seg / (0.2 * std_val), order=2)
                except:
                    sampEn = np.nan

            feats.append([mean_val, sampEn])

        feats = np.asarray(feats)

        # Column-wise NaN replacement
        col_means = np.nanmean(feats, axis=0)
        inds = np.where(np.isnan(feats))
        feats[inds] = np.take(col_means, inds[1])

        return self._safe_zscore(feats)

    # -----------------------------------------------------------
    # Segment-level features (CRITICAL FIX)
    # -----------------------------------------------------------
    def extract_segment_features(self, signal, segments, fs, modality=None):
        features = []

        for (s, e) in segments:
            seg = signal[s:e]

            if len(seg) < 10:
                features.append([np.nan, np.nan])
                continue

            mean_val = np.mean(seg)
            std_val = np.std(seg)

            if std_val < 1e-8:
                sampEn = np.nan
            else:
                try:
                    sampEn = sample_entropy(seg / (0.2 * std_val), order=2)
                except:
                    sampEn = np.nan

            features.append([mean_val, sampEn])

        features = np.asarray(features)

        # 🔒 Safe NaN handling
        col_means = np.nanmean(features, axis=0)
        col_means[np.isnan(col_means)] = 0.0

        inds = np.where(np.isnan(features))
        features[inds] = np.take(col_means, inds[1])

        # 🔒 Safe normalization
        return self._safe_zscore(features)
