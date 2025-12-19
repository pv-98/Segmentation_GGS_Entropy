import numpy as np
from antropy import sample_entropy
from numpy.linalg import slogdet


class GGSSegmenter:
    """
    Performs segmentation.
    
    """

    def __init__(self,
                 win_sec=10,
                 step_sec=5,
                 max_segments=8,
                 penalty=1e-2,
                 tol=1e-3):
        self.win_sec = win_sec
        self.step_sec = step_sec
        self.max_segments = max_segments
        self.penalty = penalty
        self.tol = tol

    # ----------------------------------------------------------------------
    # Gaussian segmentation utilities
    # ----------------------------------------------------------------------
    def _segment_score(self, X):
        if X.shape[0] <= 1:
            return 0
        cov = np.cov(X, rowvar=False)
        cov += np.eye(cov.shape[0]) * 1e-6
        _, logdet = slogdet(cov)
        return -0.5 * X.shape[0] * logdet

    def _best_split_gain(self, X, i, j):
        base_ll = self._segment_score(X[i:j, :])
        best_gain, best_k = -np.inf, None

        for k in range(i + 1, j):
            ll_left = self._segment_score(X[i:k, :])
            ll_right = self._segment_score(X[k:j, :])
            gain = (ll_left + ll_right - base_ll) - self.penalty

            if gain > best_gain:
                best_gain, best_k = gain, k

        return best_k, best_gain

    def _ggs(self, X):
        n = X.shape[0]
        segments = [(0, n)]

        while len(segments) < self.max_segments:
            best_gain, best_k, best_idx = -np.inf, None, None

            for idx, (i, j) in enumerate(segments):
                k, gain = self._best_split_gain(X, i, j)
                if gain > best_gain:
                    best_gain, best_k, best_idx = gain, k, idx

            if best_gain <= self.tol or best_k is None:
                break

            i, j = segments.pop(best_idx)
            segments.insert(best_idx, (i, best_k))
            segments.insert(best_idx + 1, (best_k, j))

        return sorted(segments, key=lambda x: x[0])

    # ----------------------------------------------------------------------
    # Sliding window features (mean + SampEn)
    # ----------------------------------------------------------------------
    def _sliding_features(self, signal, fs):
        win = int(self.win_sec * fs)
        step = int(self.step_sec * fs)

        means, entropies, timestamps = [], [], []

        for start in range(0, len(signal) - win, step):
            win_sig = signal[start:start + win]
            means.append(np.mean(win_sig))

            std_val = np.std(win_sig)
            if std_val < 1e-8:
                se = np.nan
            else:
                try:
                    se = sample_entropy(win_sig / (0.2 * std_val), order=2)
                except:
                    se = np.nan

            entropies.append(se)
            timestamps.append(start + win // 2)

        entropies = np.nan_to_num(entropies, nan=np.nanmean(entropies))

        feats = np.column_stack([means, entropies])
        feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)

        return feats, np.array(timestamps)

    # ----------------------------------------------------------------------
    # Segment a single modality
    # ----------------------------------------------------------------------
    def segment_modality(self, signal, fs, modality=None):
        """
        Input:
            signal : 1D preprocessed numpy array
            fs      : sampling rate of this modality
        Output:
            dict: {segments, timestamps, features}
        """
        feats, ts = self._sliding_features(signal, fs)
        segs = self._ggs(feats)

        return {
            "segments": segs,
            "timestamps": ts,
            "features": feats
        }

    # ----------------------------------------------------------------------
    # Segment Trip_4 & Trip_5 for all modalities
    # ----------------------------------------------------------------------
    def segment_user(self, user_data, preprocessor):
        """
        user_data format (from HexoskinDataLoader):
            user_data["Trip_4"]["ecg"] = DataFrame
            user_data["Trip_4"]["abd"] = DataFrame
            ...

        Only Trip_4 & Trip_5 are processed.

        preprocessor: SignalPreprocessor instance
        """
        results = {}

        for trip in ["Trip_4", "Trip_5"]:
            if trip not in user_data:
                continue

            results[trip] = {}

            # Loop each modality separately
            for mod in ["ecg", "abd", "tho", "acc"]:
                df = user_data[trip].get(mod)

                if df is None or df.empty:
                    results[trip][mod] = None
                    continue

                # Extract first column as signal
                raw = df.iloc[:, 0].values.astype(float)

                # Preprocess using correct fs
                if mod == "ecg":
                    sig = preprocessor.preprocess_ecg(raw)
                    fs = preprocessor.fs_dict["ecg"]
                elif mod in ["abd", "tho"]:
                    sig = preprocessor.preprocess_resp(raw)
                    fs = preprocessor.fs_dict["resp"]
                else:  # ACC
                    sig = preprocessor.preprocess_acc(raw)
                    fs = preprocessor.fs_dict["acc"]

                results[trip][mod] = self.segment_modality(sig, fs)

        return results
