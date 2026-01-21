import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample


class SignalPreprocessor:
    """
    Preprocessing ecg, respiration, and accelerometer signals
    """

    def __init__(self, powerline_freq=50):
        """
        Args:
            powerline_freq (int): 50 or 60 Hz depending on country
        """
        self.powerline_freq = powerline_freq

        # Sampling rates (Hz)
        self.target_fs = 128
        self.fs_dict = {
            "ecg": self.target_fs,
            "resp": self.target_fs,
            "acc": self.target_fs
        }

        # Bandpass filter ranges (Hz)
        self.filter_ranges = {
            "ecg": (0.5, 40),
            "resp": (0.05, 3),
            "acc": (0.25, 20)
        }

    # -------------------------------------------------
    # Butterworth Bandpass
    # -------------------------------------------------
    def butter_bandpass_filter(self, data, lowcut, highcut, fs, order=4):
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist

        b, a = butter(order, [low, high], btype="band")

        if data.ndim == 1:
            return filtfilt(b, a, data)
        else:
            return np.vstack([
                filtfilt(b, a, data[:, i])
                for i in range(data.shape[1])
            ]).T

    # -------------------------------------------------
    # Notch filter (Powerline removal)
    # -------------------------------------------------
    def notch_filter(self, data, fs, Q=30):
        """
        Apply notch filter at powerline frequency (50/60 Hz)

        Args:
            data (np.ndarray): ECG signal
            fs (float): Sampling frequency
            Q (float): Quality factor (higher = narrower notch)
        """
        f0 = self.powerline_freq
        b, a = iirnotch(w0=f0, Q=Q, fs=fs)
        return filtfilt(b, a, data)

    # -------------------------------------------------
    # Normalization
    # -------------------------------------------------
    def normalize_signal(self, data):
        return (data - np.mean(data)) / (np.std(data) + 1e-8)

    # -------------------------------------------------
    # ECG preprocessing (Bandpass + Notch)
    # -------------------------------------------------
    def preprocess_ecg(self, ecg_signal):
        orig_fs = self.fs_dict["ecg"]
        lowcut, highcut = self.filter_ranges["ecg"]

        # 1) Bandpass
        filtered = self.butter_bandpass_filter(
            ecg_signal, lowcut, highcut, orig_fs, order=4
        )

        # 2) Notch (50/60 Hz)
        #filtered = self.notch_filter(filtered, orig_fs)

        # 3) Normalize
        filtered = self.normalize_signal(filtered)
        return self.downsample(filtered, orig_fs)

    # -------------------------------------------------
    # Respiration preprocessing
    # -------------------------------------------------
    def preprocess_resp(self, resp_signal):
        orig_fs = self.fs_dict["resp"]
        lowcut, highcut = self.filter_ranges["resp"]

        filtered = self.butter_bandpass_filter(
            resp_signal, lowcut, highcut, orig_fs, order=4
        )
        filtered = self.normalize_signal(filtered)

        return self.downsample(filtered, orig_fs)

    # -------------------------------------------------
    # Accelerometer preprocessing
    # -------------------------------------------------
    def preprocess_acc(self, acc_signal):
        orig_fs = self.fs_dict["acc"]
        lowcut, highcut = self.filter_ranges["acc"]

        filtered = self.butter_bandpass_filter(
            acc_signal, lowcut, highcut, orig_fs, order=4
        )
        filtered = self.normalize_signal(filtered)
        return self.downsample(filtered, orig_fs)
    
    def downsample(self, signal, orig_fs, target_fs=128):
        if orig_fs == target_fs:
            return signal
        n = int(len(signal) * target_fs / orig_fs)
        return resample(signal, n)
