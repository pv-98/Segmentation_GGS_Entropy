import numpy as np
from scipy.signal import butter, filtfilt


class SignalPreprocessor:
    """
    Preprocessing ecg, respiration, and accelerometer signals
    """

    def __init__(self):
        # Define sampling rates (Hz)
        self.fs_dict = {
            "ecg": 256,
            "resp": 128,
            "acc": 64
        }

        # Define bandpass filter ranges (Hz)
        self.filter_ranges = {
            "ecg": (0.05, 150),
            "resp": (0.05, 3),
            "acc": (0.25, 20)
        }

    
    # Butterworth Filtering
    
    def butter_bandpass_filter(self, data, lowcut, highcut, fs, order=4):
        """
        Applies Butterworth bandpass filter.

        Args:
            data (np.ndarray): Input 1D or 2D signal.
            lowcut (float): Low cutoff frequency (Hz)
            highcut (float): High cutoff frequency (Hz)
            fs (float): Sampling frequency
            order (int): Filter order (default=4)

        Returns:
            np.ndarray: Bandpass filtered signal
        """
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype="band")
        if data.ndim == 1:
            return filtfilt(b, a, data)
        else:
            # Apply filter to each column (multi-axis accelerometer)
            return np.vstack([filtfilt(b, a, data[:, i]) for i in range(data.shape[1])]).T

    
    # Normalization
    
    def normalize_signal(self, data):
        """Zero-mean, unit-variance normalization."""
        return (data - np.mean(data)) / (np.std(data) + 1e-8)

    
    # Preprocessing 
    
    def preprocess_ecg(self, ecg_signal):
        """Apply bandpass filter and normalization for ECG."""
        fs = self.fs_dict["ecg"]
        lowcut, highcut = self.filter_ranges["ecg"]
        filtered = self.butter_bandpass_filter(ecg_signal, lowcut, highcut, fs, order=4)
        return self.normalize_signal(filtered)

    def preprocess_resp(self, resp_signal):
        """Apply bandpass filter and normalization for Respiration (ABD/THO)."""
        fs = self.fs_dict["resp"]
        lowcut, highcut = self.filter_ranges["resp"]
        filtered = self.butter_bandpass_filter(resp_signal, lowcut, highcut, fs, order=4)
        return self.normalize_signal(filtered)

    def preprocess_acc(self, acc_signal):
        """
        Apply bandpass filter and normalization for Accelerometer signals.
    
        """
        fs = self.fs_dict["acc"]
        lowcut, highcut = self.filter_ranges["acc"]
        filtered = self.butter_bandpass_filter(acc_signal, lowcut, highcut, fs, order=4)
        return self.normalize_signal(filtered)
