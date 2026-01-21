import numpy as np
from scipy.signal import find_peaks
import neurokit2 as nk


HRV_TIME = [
 'HRV_MeanNN','HRV_SDNN','HRV_RMSSD','HRV_pNN50',
 'HRV_MinNN','HRV_MaxNN','HRV_MedianNN','HRV_MeanHR','HRV_STDHR'
]

HRV_FREQ = [
 'HRV_LF','HRV_HF','HRV_LFHF'
]

HRV_NONLIN = [
 'HRV_SD1','HRV_SD2','HRV_S','HRV_CSI','HRV_CVI'
]

ALL_HRV = HRV_TIME + HRV_FREQ + HRV_NONLIN

RSP_ALL = [
 'RSP_Rate_Mean','RSP_Rate_SD','RSP_Rate_Min','RSP_Rate_Max',
 'RSP_Amplitude_Mean','RSP_Amplitude_SD',
 'RSP_Interval_Mean','RSP_Interval_SD'
]


# -------------------------------------------------
# True ECG HRV extractor (Pan–Tompkins style)
# -------------------------------------------------
def extract_ecg_hrv(ecg, fs):

    # Step 1: differentiation + squaring
    diff = np.diff(ecg, prepend=ecg[0])
    squared = diff ** 2

    # Step 2: Flattop smoothing
    def flattop_filter(sig, fs, window_ms=60):
        N = int(window_ms/1000*fs)
        if N < 5: return sig
        n = np.arange(N)
        a0,a1,a2,a3,a4 = 0.2155789,0.4166316,0.27726316,0.08357895,0.006947
        w = (a0 - a1*np.cos(2*np.pi*n/(N-1))
             + a2*np.cos(4*np.pi*n/(N-1))
             - a3*np.cos(6*np.pi*n/(N-1))
             + a4*np.cos(8*np.pi*n/(N-1)))
        return np.convolve(sig, w/np.sum(w), mode="same")

    smoothed = flattop_filter(squared, fs)

    # Step 3: 150 ms integrator
    win = int(0.150*fs)
    integrated = np.convolve(smoothed, np.ones(win)/win, mode="same")

    # Step 4: adaptive threshold
    thr = 0.35*np.max(integrated)
    peaks, _ = find_peaks(integrated, height=thr, distance=int(0.2*fs))
    if len(peaks) < 2:
        return np.nan, np.nan

    # Step 5: local correction
    r_peaks = []
    rad = int(0.05*fs)
    for p in peaks:
        s,e = max(0,p-rad), min(len(ecg),p+rad)
        r_peaks.append(np.argmax(ecg[s:e])+s)
    r_peaks = np.array(sorted(r_peaks))

    # Step 6: RR + HR
    rr = np.diff(r_peaks)/fs*1000
    hr = 60000/rr

    # Step 7: HRV metrics
    return np.mean(rr), np.mean(hr)          
                   
   


# ---------------- Respiration Rate ----------------
def respiration_rate(resp, fs):
    peaks, _ = find_peaks(resp, distance=int(1.5*fs), prominence=0.2)
    if len(peaks) < 2:
        return np.nan
    return 60.0 * len(peaks) / (len(resp) / fs)


# ---------------- ACC RMS Magnitude ----------------
def acc_rms(acc):
    return np.sqrt(np.mean(acc**2))

# def extract_ecg_all_features(ecg, fs):
#     try:
#         _, rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs)
#         hrv_time = nk.hrv_time(rpeaks, sampling_rate=fs)
#         hrv_freq = nk.hrv_frequency(rpeaks, sampling_rate=fs)
#         hrv_nonlin = nk.hrv_nonlinear(rpeaks, sampling_rate=fs)
#         return np.hstack([hrv_time.values[0], hrv_freq.values[0], hrv_nonlin.values[0]])
#     except:
#         return None
    
# def extract_resp_all_features(resp, fs):
#     try:
#         rsp, info = nk.rsp_process(resp, sampling_rate=fs)
#         interval = nk.rsp_intervalrelated(rsp)
#         rvt = nk.rsp_rvt(rsp)
#         rrv = nk.rsp_rrv(rsp)
#         return np.hstack([interval.values[0], rvt.values[0], rrv.values[0]])
#     except:
#         return None


# def extract_ecg_all_features(ecg, fs):
#     # R peak detection
#     print("      ECG std:", np.std(ecg))
#     peaks,_ = find_peaks(ecg, distance=int(0.25*fs), prominence=np.std(ecg))
#     print("      R peaks:", len(peaks))

#     if len(peaks) < 3:
#         return None

#     rr = np.diff(peaks)/fs  # seconds

#     hr = 60/rr

#     # Micro HRV features
#     return np.array([
#         np.mean(rr),                    # Mean RR
#         np.std(rr),                     # SDNN
#         np.sqrt(np.mean(np.diff(rr)**2)),# RMSSD
#         np.mean(np.abs(np.diff(rr))>0.05),# pNN50
#         np.mean(hr),                    # Mean HR
#         np.std(hr),                     # HR STD
#         np.std(rr)/np.mean(rr),         # CV
#         np.min(rr), np.max(rr),
#         np.median(rr)
#     ])

# def extract_resp_all_features(resp, fs):
#     print("      Resp std:", np.std(resp))
#     peaks,_ = find_peaks(resp, distance=int(1.2*fs), prominence=np.std(resp))
#     print("      Detected peaks:", len(peaks))

#     if len(peaks) < 3:
#         return None

#     ibi = np.diff(peaks)/fs  # inter-breath intervals
#     print("      Mean IBI:", np.mean(ibi))

#     rate = 60/ibi

#     return np.array([
#         np.mean(rate),
#         np.std(rate),
#         np.std(ibi),
#         np.mean(np.abs(np.diff(ibi))),
#         np.min(rate), np.max(rate),
#         np.std(rate)/np.mean(rate),
#         np.median(rate),
#         np.mean(ibi)
#     ])

def extract_resp_all_features(resp, fs):
    try:
        rsp,_ = nk.rsp_process(resp, sampling_rate=fs)
        df = nk.rsp_intervalrelated(rsp)
        return df.reindex(columns=RSP_ALL).fillna(0).values[0]
    except:
        return None


def extract_ecg_all_features(ecg, fs):
    try:
        _, rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs)
        df = nk.hrv(rpeaks, sampling_rate=fs)
        return df.reindex(columns=ALL_HRV).fillna(0).values[0]
    except:
        return None
    




