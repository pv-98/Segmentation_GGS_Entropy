import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.dataloader import HexoskinDataLoader
from data.preprocess import SignalPreprocessor
from segmentation.segment import GGSSegmenter      
from segmentation.feature_comparison import FeatureComparator  
from clustering.k_means import SegmentKMeansClustering

from utils.plot_visualization import (
    plot_segmentation,
    plot_feature_clusters,
    plot_centroids,
    plot_preprocessed_signal
)

from utils.output_feature_visualization import (
    plot_raw_feature_space,
    plot_pca,
    plot_tsne
)
from models.cv_trainer import run_fused_cv, run_global_cv, run_rf_cv, run_xgb_cv, run_per_modality_cv, run_late_fusion, run_global_modality_cv, run_global_late_fusion

# ----------------------------
# Helper functions
# ----------------------------

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def extract_signal_array(df: pd.DataFrame, modality: str) -> np.ndarray:
    """
    Extract correct signal based on modality.
    """
    if modality == "ecg":
        if "ECG_1" not in df.columns:
            raise ValueError("ECG_1 column not found")
        return df["ECG_1"].to_numpy(dtype=float)

    elif modality == "abd":
        if "rsp_abd" not in df.columns:
            raise ValueError("rsp_abd column not found")
        return df["rsp_abd"].to_numpy(dtype=float)

    elif modality == "tho":
        if "rsp_tho" not in df.columns:
            raise ValueError("rsp_tho column not found")
        return df["rsp_tho"].to_numpy(dtype=float)

    elif modality == "acc":
        required = ["acc_x", "acc_y", "acc_z"]
        for c in required:
            if c not in df.columns:
                raise ValueError(f"{c} column not found")

        acc_x = df["acc_x"].to_numpy(dtype=float)
        acc_y = df["acc_y"].to_numpy(dtype=float)
        acc_z = df["acc_z"].to_numpy(dtype=float)

        # ✅ magnitude
        acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
        return acc_mag

    else:
        raise ValueError(f"Unknown modality: {modality}")



def preprocess_by_modality(
    preprocessor: SignalPreprocessor,
    modality: str,
    signal: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Uses SignalPreprocessor to filter & normalize a signal
    and returns (processed_signal, sampling_rate).
    ABD and THO share the respiration pipeline.
    """
    if modality == "ecg":
        processed = preprocessor.preprocess_ecg(signal)
        fs = preprocessor.fs_dict["ecg"]
    elif modality in ("abd", "tho"):
        processed = preprocessor.preprocess_resp(signal)
        fs = preprocessor.fs_dict["resp"]
    elif modality == "acc":
        processed = preprocessor.preprocess_acc(signal)
        fs = preprocessor.fs_dict["acc"]
    else:
        raise ValueError(f"Unknown modality: {modality}")
    return processed, fs


# ----------------------------
# Main pipeline
# ----------------------------

def main():
    # ---- Config ----
    base_dir = "dataset/Hexoskin_all_42"
    output_dir = "outputs"
    ensure_dir(output_dir)

    modalities = ["ecg", "abd", "tho"]
    ref_trip = "Trip_1"
    seg_trips = ["Trip_4", "Trip_5"]

    # ---- Instantiate core classes ----
    dataloader = HexoskinDataLoader(base_dir=base_dir)
    preprocessor = SignalPreprocessor()
    segmenter = GGSSegmenter(
        win_sec=10,
        step_sec=5,
        max_segments=8,
        penalty=1e-2,
        tol=1e-3,
    )
    feature_comparator = FeatureComparator()
    kmeans_clusterer = SegmentKMeansClustering(num_clusters=2, random_state=42)

    # ---- Load all users & trips ----
    all_data: Dict[str, Dict[str, Dict[str, pd.DataFrame]]] = dataloader.load_all_users()

    # To store features of class 0 and class 1 per modality
    class0_features: Dict[str, List[np.ndarray]] = {m: [] for m in modalities}
    class1_features: Dict[str, List[np.ndarray]] = {m: [] for m in modalities}

    # ----------------------------
    # Loop over users
    # ----------------------------
    for user_id, user_trips in all_data.items():
    #or user_id, user_trips in list(all_data.items())[:1]:  # DEBUG: process only first user
        print(f"\n=== Processing {user_id} ===")

        # ---- 1) Build reference features from Trip_1 (baseline / normal) ----
        if ref_trip not in user_trips:
            print(f"  {ref_trip} missing for {user_id}, skipping this user.")
            continue

        ref_trip_data = user_trips[ref_trip]

        ref_features_per_modality: Dict[str, np.ndarray] = {}

        for modality in modalities:
            df_ref = ref_trip_data.get(modality, pd.DataFrame())
            if df_ref.empty:
                print(f"  {user_id} - {ref_trip} - {modality.upper()} is empty, skipping.")
                continue

            try:
                raw_signal = extract_signal_array(df_ref, modality=modality)
            except ValueError as e:
                print(f"  {user_id} - {ref_trip} - {modality.upper()}: {e}")
                continue

            proc_signal, fs = preprocess_by_modality(preprocessor, modality, raw_signal)

            #plot_preprocessed_signal(raw=raw_signal, processed=proc_signal, fs=fs, title=f"{user_id} | {ref_trip} | {modality.upper()} Preprocessing")

            # Extract global (Trip_1) features: mean & entropy (no segmentation)
            ref_features = feature_comparator.extract_trip1_features(
                signal=proc_signal,
                fs=fs,
                modality=modality,
            )
            ref_features_per_modality[modality] = ref_features

        # ---- 2) Segment Trip_4 and Trip_5, extract segment features, cluster ----
        for trip in seg_trips:
            if trip not in user_trips:
                print(f"  {trip} missing for {user_id}, skipping this trip.")
                continue

            trip_data = user_trips[trip]
            print(f"  --- {trip} ---")

            for modality in modalities:
                df_seg = trip_data.get(modality, pd.DataFrame())
                if df_seg.empty:
                    print(f"    {trip} - {modality.upper()} is empty, skipping.")
                    continue

                if modality not in ref_features_per_modality:
                    print(f"    No reference features for {modality.upper()} from {ref_trip}, skipping.")
                    continue

                try:
                    raw_signal = extract_signal_array(df_seg, modality=modality)
                except ValueError as e:
                    print(f"    {user_id} - {trip} - {modality.upper()}: {e}")
                    continue

                proc_signal, fs = preprocess_by_modality(preprocessor, modality, raw_signal)

                # (a) Segment signal using GGS-based segmenter (pure segmentation logic)
                seg_info = segmenter.segment_modality(
                    signal=proc_signal,
                    fs=fs,
                    modality=modality
                )
                segments = seg_info["segments"]
                # `segments` expected as list of (start_idx, end_idx) pairs (window indices or sample indices)

                if len(segments) == 0:
                    print(f"    No segments found for {modality.upper()} in {trip}.")
                    continue

                # (b) Extract features (mean, entropy) for each segment
                print("DEBUG segments =", segments)
                print("DEBUG type =", type(segments))
                if len(segments) > 0:
                    print("DEBUG first element =", segments[0], "len =", len(segments[0]))

                seg_features = feature_comparator.extract_segment_features(
                    signal=proc_signal,
                    segments=segments,
                    fs=fs,
                    modality=modality
                )  # shape: [num_segments, feature_dim]

                if seg_features.size == 0:
                    print(f"    No segment features computed for {modality.upper()} in {trip}.")
                    continue

                # (c) Cluster segments relative to Trip_1 reference features
                ref_features = ref_features_per_modality[modality]
                labels = kmeans_clusterer.fit_predict(
                    segment_features=seg_features,
                    reference_features=ref_features
                )  # array of 0/1

                neuro_feats = feature_comparator.extract_segment_neuro_features(proc_signal, segments, fs, modality)

                for nf, label in zip(neuro_feats, labels):
                    if label == 0:
                        class0_features[modality].append(nf)
                    else:
                        class1_features[modality].append(nf)

               

                # (d) Store features into class 0 and class 1 containers
                # for feat_vec, label in zip(seg_features, labels):
                #     if label == 0:
                #         class0_features[modality].append(feat_vec)
                #     else:
                #         class1_features[modality].append(feat_vec)

    # ----------------------------
    # Save aggregated features
    # ----------------------------
    for modality in modalities:
        if len(class0_features[modality]) > 0:
            class0_arr = np.vstack(class0_features[modality])
        else:
            class0_arr = np.empty((0,))  

        if len(class1_features[modality]) > 0:
            class1_arr = np.vstack(class1_features[modality])
        else:
            class1_arr = np.empty((0,))

        np.save(os.path.join(output_dir, f"{modality}_class0_neuro.npy"), class0_arr)
        np.save(os.path.join(output_dir, f"{modality}_class1_neuro.npy"), class1_arr)

        print(f"\nSaved {modality.upper()} features:")
        print(f"  class0: {class0_arr.shape}")
        print(f"  class1: {class1_arr.shape}")

        #plot_raw_feature_space(class0_arr, class1_arr, f"{modality.upper()} – Raw Feature Space", modality, output_dir)
        #plot_pca(class0_arr, class1_arr, f"{modality.upper()} – PCA", modality, output_dir)
        #plot_tsne(class0_arr, class1_arr, f"{modality.upper()} – t-SNE", modality, output_dir)
    




    for mod in ["ecg","abd","tho"]:
        run_per_modality_cv(mod)

    run_late_fusion()

    # print("\n================ MULTIMODAL XGB CROSS-VALIDATION ================")
    # run_xgb_cv(k=5)
    # print("\n================ MULTIMODAL RF CROSS-VALIDATION ================")
    # run_rf_cv(k=5)


    # print("\n================ GLOBAL (NO SEGMENTATION) FEATURES ================")

    # global_X, global_y = [], []

    # for user_id, user_trips in all_data.items():
    #     print(f"\n--- Global features for {user_id} ---")
    #     for trip in ["Trip_1","Trip_4","Trip_5"]:
    #         label = 0 if trip=="Trip_1" else 1
    #         if trip not in user_trips: continue

    #         for mod in modalities:
    #             df = user_trips[trip].get(mod,pd.DataFrame())
    #             if df.empty: continue
    #             raw = extract_signal_array(df,mod)
    #             proc,fs = preprocess_by_modality(preprocessor,mod,raw)
    #             feat = feature_comparator.extract_segment_neuro_features(proc,fs,mod)
    #             global_X.append(feat)
    #             global_y.append(label)

    # global_X = np.vstack(global_X)
    # global_y = np.array(global_y)

    # np.save("outputs/global_X_neuro.npy",global_X)
    # np.save("outputs/global_y_neuro.npy",global_y)

    # print("Global X:",global_X.shape)
    # run_global_cv(k=5,epochs=40,batch_size=64)


    print("\n================ GLOBAL NO-SEGMENTATION FEATURES =================")

    global_feats = {m: {"X":[], "y":[]} for m in modalities}

    for user_id, user_trips in all_data.items():
        for trip in ["Trip_1","Trip_4","Trip_5"]:
            if trip not in user_trips: 
                continue
            label = 0 if trip=="Trip_1" else 1

            for mod in modalities:
                df = user_trips[trip].get(mod,pd.DataFrame())
                if df.empty: continue

                raw = extract_signal_array(df,mod)
                proc,fs = preprocess_by_modality(preprocessor,mod,raw)

                f = feature_comparator.extract_global_trip_features(proc,fs,mod)
                if f is None: continue

                global_feats[mod]["X"].append(f)
                global_feats[mod]["y"].append(label)
    
    for mod in modalities:
        X = np.vstack(global_feats[mod]["X"])
        y = np.array(global_feats[mod]["y"])
        np.save(f"outputs/{mod}_global_X_neuro.npy",X)
        np.save(f"outputs/{mod}_global_y_neuro.npy",y)
        print(f"{mod.upper()} GLOBAL:",X.shape)

    for m in modalities:
        run_global_modality_cv(m)

    run_global_late_fusion()






if __name__ == "__main__":
    main()
