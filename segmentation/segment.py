import numpy as np
from antropy import sample_entropy
from numpy.linalg import slogdet
from segmentation.physiological_features import extract_ecg_hrv, respiration_rate, acc_rms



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
    # Sliding window features 
    # ----------------------------------------------------------------------
    def _sliding_features(self, signal, fs, modality):
        win = int(self.win_sec * fs)
        step = int(self.step_sec * fs)

        feats, ts = [], []

        for start in range(0, len(signal)-win, step):
            seg = signal[start:start+win]

            mean_val = np.mean(seg)
            std = np.std(seg)
            try:
                se = sample_entropy(seg/(0.2*std), order=2) if std>1e-8 else np.nan
            except:
                se = np.nan

            if modality=="ecg":
                rr, hrm = extract_ecg_hrv(seg,fs)
                feats.append([mean_val, se])


            elif modality in ["abd","tho"]:
                rr = respiration_rate(seg, fs)
                feats.append([mean_val, se])

            else:  # ACC
                rms = acc_rms(seg)
                feats.append([mean_val, se])

            ts.append(start+win//2)

        feats = np.nan_to_num(feats, nan=np.nanmean(feats,axis=0))
        feats = (feats-feats.mean(axis=0))/(feats.std(axis=0)+1e-8)
        return np.asarray(feats), np.asarray(ts)


    # ----------------------------------------------------------------------
    # Segment a single modality
    # ----------------------------------------------------------------------
    # def segment_modality(self, signal, fs, modality=None):
    #     """
    #     Input:
    #         signal : 1D preprocessed numpy array
    #         fs      : sampling rate of this modality
    #     Output:
    #         dict: {segments, timestamps, features}
    #     """
    #     feats, ts = self._sliding_features(signal, fs, modality)
    #     segs = self._ggs(feats)

    #     return {
    #         "segments": segs,
    #         "timestamps": ts,
    #         "features": feats
    #     }

    def segment_modality(self, signal, fs, modality=None):
        feats, ts = self._sliding_features(signal, fs, modality)

        frame_segs = self._ggs(feats)

        # Convert frame indices → sample indices
        sample_segs = []
        for i,j in frame_segs:
            s = ts[i] - int(self.win_sec*fs//2)
            e = ts[j-1] + int(self.win_sec*fs//2)
            s = max(0, s); e = min(len(signal), e)
            sample_segs.append((s,e))

        return {
            "segments": sample_segs,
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
