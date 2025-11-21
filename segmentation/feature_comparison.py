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
    # Extract baseline (Trip_1) features (mean + entropy)
    # -----------------------------------------------------------
    def extract_trip1_features(self, signal, fs):
        win = int(self.win_sec * fs)
        step = int(self.step_sec * fs)

        means, entropies = [], []

        for start in range(0, len(signal) - win, step):
            window = signal[start:start + win]
            means.append(np.mean(window))

            std_val = np.std(window)
            if std_val < 1e-8:
                se = np.nan
            else:
                try:
                    se = sample_entropy(window / (0.2 * std_val), order=2)
                except:
                    se = np.nan

            entropies.append(se)

        entropies = np.nan_to_num(entropies, nan=np.nanmean(entropies))

        baseline_feat = np.column_stack([means, entropies])
        baseline_feat = (baseline_feat - baseline_feat.mean(axis=0)) / (baseline_feat.std(axis=0) + 1e-8)

        return baseline_feat

    # -----------------------------------------------------------
    # Compute distance metrics
    # -----------------------------------------------------------
    def _compare_two_vectors(self, v1, v2):
        v1 = np.array(v1)
        v2 = np.array(v2)

        euclid = np.linalg.norm(v1 - v2)
        cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)

        return {
            "euclidean": euclid,
            "cosine": cosine,
            "abs_diff": np.abs(v1 - v2).tolist()
        }

    # -----------------------------------------------------------
    # Compare Trip_1 features against each segment’s centroid
    # -----------------------------------------------------------
    def compare_segments(self, baseline_features, segment_features, segments):
        """
        baseline_features: (n_baseline_windows, 2)
        segment_features : (n_seg_windows, 2)
        segments         : list of (start, end) indices from GGS

        For each segment, compute:
          - centroid
          - distance to Trip_1 mean centroid
        """
        results = []

        # Trip_1 centroid (mean baseline state)
        baseline_centroid = baseline_features.mean(axis=0)

        for (s, e) in segments:
            seg_feat = segment_features[s:e]

            if len(seg_feat) == 0:
                continue

            seg_centroid = seg_feat.mean(axis=0)

            metrics = self._compare_two_vectors(baseline_centroid, seg_centroid)

            results.append({
                "segment_range": (s, e),
                "segment_centroid": seg_centroid.tolist(),
                "baseline_centroid": baseline_centroid.tolist(),
                "metrics": metrics
            })

        return results

    # -----------------------------------------------------------
    # Full comparison across modalities for a user
    # -----------------------------------------------------------
    def compare_user(self, user_data, segments_output, preprocessor):
        """
        user_data: raw data from DataLoader (all trips)
        segments_output: output from GGSSegmenter.segment_user
                        (containing Trip_4 & Trip_5 segmentation)
        """
        result = {}

        for trip in ["Trip_4", "Trip_5"]:
            if trip not in segments_output:
                continue

            result[trip] = {}

            for mod in ["ecg", "abd", "tho", "acc"]:
                if mod not in user_data.get("Trip_1", {}):
                    continue

                # ---- 1. Preprocess Trip_1 signal ----
                df = user_data["Trip_1"][mod]
                if df is None or df.empty:
                    continue

                raw = df.iloc[:, 0].values.astype(float)

                if mod == "ecg":
                    sig1 = preprocessor.preprocess_ecg(raw)
                    fs = preprocessor.fs_dict["ecg"]
                elif mod in ["abd", "tho"]:
                    sig1 = preprocessor.preprocess_resp(raw)
                    fs = preprocessor.fs_dict["resp"]
                else:
                    sig1 = preprocessor.preprocess_acc(raw)
                    fs = preprocessor.fs_dict["acc"]

                trip1_features = self.extract_trip1_features(sig1, fs)

                # ---- 2. Get the segment data for Trip_4/Trip_5 ----
                seg_info = segments_output[trip][mod]
                if seg_info is None:
                    continue

                seg_feats = seg_info["features"]
                segs = seg_info["segments"]

                # ---- 3. Compare ----
                result[trip][mod] = self.compare_segments(trip1_features, seg_feats, segs)

        return result
