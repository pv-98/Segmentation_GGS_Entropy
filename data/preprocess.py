import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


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
        self.fs_dict = {
            "ecg": 256,
            "resp": 128,
            "acc": 64
        }

        # Bandpass filter ranges (Hz)
        self.filter_ranges = {
            "ecg": (0.05, 120),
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
        fs = self.fs_dict["ecg"]
        lowcut, highcut = self.filter_ranges["ecg"]

        # 1) Bandpass
        filtered = self.butter_bandpass_filter(
            ecg_signal, lowcut, highcut, fs, order=4
        )

        # 2) Notch (50/60 Hz)
        filtered = self.notch_filter(filtered, fs)

        # 3) Normalize
        return self.normalize_signal(filtered)

    # -------------------------------------------------
    # Respiration preprocessing
    # -------------------------------------------------
    def preprocess_resp(self, resp_signal):
        fs = self.fs_dict["resp"]
        lowcut, highcut = self.filter_ranges["resp"]

        filtered = self.butter_bandpass_filter(
            resp_signal, lowcut, highcut, fs, order=4
        )
        return self.normalize_signal(filtered)

    # -------------------------------------------------
    # Accelerometer preprocessing
    # -------------------------------------------------
    def preprocess_acc(self, acc_signal):
        fs = self.fs_dict["acc"]
        lowcut, highcut = self.filter_ranges["acc"]

        filtered = self.butter_bandpass_filter(
            acc_signal, lowcut, highcut, fs, order=4
        )
        return self.normalize_signal(filtered)
