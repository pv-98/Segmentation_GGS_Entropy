import numpy as np
from antropy import sample_entropy
from segmentation.physiological_features import extract_ecg_hrv, respiration_rate, acc_rms, extract_ecg_all_features, extract_resp_all_features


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

        for start in range(0, len(signal)-win, step):
            seg = signal[start:start+win]

            mean_val = np.mean(seg)
            std = np.std(seg)
            try:
                se = sample_entropy(seg/(0.2*std), order=2) if std>1e-8 else np.nan
            except:
                se = np.nan

            # ---------------- ECG ----------------
            if modality=="ecg":
                rr, hrm = extract_ecg_hrv(seg,fs)
                feats.append([mean_val,se])

            # ---------------- Resp ----------------
            elif modality in ["abd","tho"]:
                rr = respiration_rate(seg,fs)
                feats.append([mean_val,se])

            # ---------------- ACC -----------------
            else:
                rms = acc_rms(seg)
                feats.append([mean_val,se])

        feats = np.nan_to_num(feats, nan=np.nanmean(feats,axis=0))
        return self._safe_zscore(feats)

    

    # -----------------------------------------------------------
    # Segment-level features 
    # -----------------------------------------------------------
    
    def extract_segment_features(self, signal, segments, fs, modality):
        F = []
        for s,e in segments:
            seg = signal[s:e]
            mean_val = np.mean(seg)
            std = np.std(seg)
            try:
                se = sample_entropy(seg/(0.2*std), order=2) if std>1e-8 else np.nan
            except:
                se = np.nan

            if modality=="ecg":
                rr, hrm = extract_ecg_hrv(seg,fs)
                F.append([mean_val,se])

            elif modality in ["abd","tho"]:
                rr = respiration_rate(seg,fs)
                F.append([mean_val,se])

            else:
                rms = acc_rms(seg)
                F.append([mean_val,se])

        F = np.nan_to_num(F, nan=np.nanmean(F,axis=0))
        return self._safe_zscore(F)
    
    def extract_global_trip_features(self, signal, fs, modality):
        # Use the SAME physiological features but over the WHOLE trip
        return self.extract_segment_neuro_features(signal, [(0,len(signal))], fs, modality)[0]
    
    def extract_segment_neuro_features(self, signal, segments, fs, modality):
        F = []
        print(f"\n[DEBUG] {modality.upper()} | fs={fs} | num_segments={len(segments)}")
        for i, (s,e) in enumerate(segments):
            seg = signal[s:e]
            print(f"  Segment {i}: length={len(seg)/fs:.2f} sec")

            if modality == "ecg":
                feat = extract_ecg_all_features(seg, fs)
            elif modality in ["abd","tho"]:
                feat = extract_resp_all_features(seg, fs)
            else:
                continue

            if feat is None:
                print("     ⚠ Feature extraction FAILED")
            else:
                print("     ✓ Feature dim:", feat.shape)
                F.append(feat)

        if len(F)==0:
            print(f"⚠ NO FEATURES FOR {modality.upper()}")
            return np.empty((0,))
        return np.vstack(F)
    




