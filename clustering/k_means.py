import numpy as np
from sklearn.cluster import KMeans


class SegmentKMeansClustering:
    """
    Clusters Trip_4 & Trip_5 segments into NORMAL vs STRESS
    using distance metrics computed against Trip_1 baseline.
    """

    def __init__(self, num_clusters=2, random_state=42):
        self.num_clusters = num_clusters
        self.random_state = random_state
        self.models = {}   # one model per modality

    # --------------------------------------------------------
    # Helper: convert segment comparison into feature vector
    # --------------------------------------------------------
    def _convert_to_feature_vector(self, comparison_result):
        """
        comparison_result item example:
        {
           "segment_range": (s, e),
           "segment_centroid": [...],
           "baseline_centroid": [...],
           "metrics": {
                "euclidean": x,
                "cosine": y,
                "abs_diff": [d1, d2]
           }
        }

        Feature vector = [euclidean, cosine, abs_diff_0, abs_diff_1]
        """
        m = comparison_result["metrics"]

        return np.array([
            m["euclidean"],
            m["cosine"],
            m["abs_diff"][0],
            m["abs_diff"][1],
        ])

    # --------------------------------------------------------
    # Fit KMeans for each modality separately
    # --------------------------------------------------------
    def fit(self, comparison_dict):
        """
        comparison_dict structure (output of FeatureComparator.compare_user):

        {
            "Trip_4": {
                "ecg": [comparison_list],
                "abd": [...],
                ...
            },
            "Trip_5": {...}
        }

        We merge Trip_4 + Trip_5 for each modality → cluster.
        """

        modalities = ["ecg", "abd", "tho", "acc"]

        for mod in modalities:
            # collect all segment feature vectors
            feat_vectors = []
            segment_keys = []  # (trip, index)

            for trip in ["Trip_4", "Trip_5"]:
                if trip not in comparison_dict:
                    continue

                seglist = comparison_dict[trip].get(mod)
                if seglist is None:
                    continue

                for i, seg in enumerate(seglist):
                    fv = self._convert_to_feature_vector(seg)
                    feat_vectors.append(fv)
                    segment_keys.append((trip, i))

            if len(feat_vectors) == 0:
                continue

            X = np.vstack(feat_vectors)

            kmeans = KMeans(n_clusters=self.num_clusters,
                            random_state=self.random_state)
            labels = kmeans.fit_predict(X)

            # store model + labels
            self.models[mod] = {
                "kmeans": kmeans,
                "segment_keys": segment_keys,
                "labels": labels
            }

        return self.models
    
    def fit_predict(self, segment_features, reference_features):
        """
        Performs clustering relative to Trip_1 reference features.
        
        segment_features: [num_segments, feature_dim]
        reference_features: [num_windows_in_trip1, feature_dim]
        """

        # Compute centroid of Trip_1 baseline
        ref_centroid = reference_features.mean(axis=0)

        # Compute distance features: difference between each segment and baseline
        diff_vectors = segment_features - ref_centroid

        # Run k-means on the difference vectors
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=self.random_state)
        labels = kmeans.fit_predict(diff_vectors)

        return labels


    # --------------------------------------------------------
    # Retrieve cluster assignments in a clean dictionary
    # --------------------------------------------------------
    def get_clustered_segments(self):
        """
        Output format:
        {
            "ecg": [
                {"trip": "Trip_4", "segment_index": i, "label": 0 or 1},
                ...
            ],
            "abd": [...],
            ...
        }
        """

        result = {}

        for mod, info in self.models.items():
            trip_seg_labels = []

            for (trip, idx), label in zip(info["segment_keys"], info["labels"]):
                trip_seg_labels.append({
                    "trip": trip,
                    "segment_index": idx,
                    "label": int(label)
                })

            result[mod] = trip_seg_labels

        return result

    # --------------------------------------------------------
    # Assign new segments (if needed)
    # --------------------------------------------------------
    def predict_new(self, mod, new_feature_vector):
        """
        Predict cluster for a new (unseen) segment feature vector for a modality.
        """
        if mod not in self.models:
            raise ValueError(f"No model trained for modality {mod}")
        return int(self.models[mod]["kmeans"].predict([new_feature_vector])[0])
