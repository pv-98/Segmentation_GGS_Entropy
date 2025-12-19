import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------
# 1. Plot segmentation boundaries on the signal
# ------------------------------------------------------
def plot_segmentation(signal, fs, segments, title="Segmentation"):
    plt.figure(figsize=(15, 4))
    t = np.arange(len(signal)) / fs

    plt.plot(t, signal, label="Signal", linewidth=1)

    # Draw segment boundaries
    for (s, e) in segments:
        plt.axvline(x=s, color='red', linestyle='--', alpha=0.7)
        plt.axvline(x=e, color='red', linestyle='--', alpha=0.7)

    plt.title(title)
    plt.xlabel("Time (sec)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()



# ------------------------------------------------------
# 2. Visualize segment features AFTER clustering
#    Features = [mean, entropy]
# ------------------------------------------------------
def plot_feature_clusters(segment_features, labels, title="Clustered Segments"):
    means = segment_features[:, 0]
    ents = segment_features[:, 1]

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(means, ents, c=labels, cmap="coolwarm", s=40)

    plt.colorbar(scatter, label="Cluster label")
    plt.xlabel("Mean")
    plt.ylabel("Sample Entropy")

    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()



# ------------------------------------------------------
# 3. Plot baseline centroid vs segment centroids
# ------------------------------------------------------
def plot_centroids(baseline_features, segment_features, segments, title="Centroid Comparison"):
    baseline_centroid = baseline_features.mean(axis=0)

    plt.figure(figsize=(6, 5))

    # Plot all baseline windows
    plt.scatter(
        baseline_features[:, 0], baseline_features[:, 1],
        alpha=0.3, color="green", label="Trip1 baseline windows"
    )

    # Plot segment centroids
    for (s, e) in segments:
        seg_centroid = segment_features[s:e].mean(axis=0)
        plt.scatter(
            seg_centroid[0], seg_centroid[1],
            color="red", edgecolor="black", s=80
        )

    # Trip_1 centroid
    plt.scatter(
        baseline_centroid[0], baseline_centroid[1],
        color="blue", marker="X", s=120, label="Baseline centroid"
    )

    plt.xlabel("Mean")
    plt.ylabel("Entropy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_preprocessed_signal(raw, processed, fs, title, max_sec=3000):
    """
    Plot raw vs preprocessed signal for sanity check
    """
    n = int(min(len(raw), max_sec * fs))

    t = np.arange(n) / fs

    plt.figure(figsize=(14, 4))

    plt.subplot(2, 1, 1)
    plt.plot(t, raw[:n], linewidth=1)
    plt.title(f"{title} - RAW")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(t, processed[:n], linewidth=1)
    plt.title(f"{title} - PREPROCESSED")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized Amplitude")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
