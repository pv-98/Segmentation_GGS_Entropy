# Segmentation_GGS_Entropy

Unsupervised segmentation and labelling of multimodal wearable physiological
recordings. The pipeline takes Hexoskin ECG, respiration (abdominal and
thoracic) and accelerometer signals, splits each recording into statistically
homogeneous segments using Greedy Gaussian Segmentation, describes every
segment by its mean and sample entropy, and clusters those descriptors against
a per-subject baseline recording into two classes. No labels are required.

## Directory structure

```
.
├── main.py                              # end-to-end pipeline
├── data/
│   ├── dataloader.py                    # HexoskinDataLoader — walks users/trips, reads CSVs
│   └── preprocess.py                    # SignalPreprocessor — filtering and normalisation
├── segmentation/
│   ├── segment.py                       # GGSSegmenter — sliding features + greedy Gaussian splits
│   └── feature_comparison.py            # FeatureComparator — baseline and segment features
├── clustering/
│   └── k_means.py                       # SegmentKMeansClustering — k-means against the baseline
└── utils/
    └── plot_visualization.py            # segmentation, cluster and centroid plots
```

## Installation

```bash
git clone https://github.com/pv-98/Segmentation_GGS_Entropy.git
cd Segmentation_GGS_Entropy

python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn antropy matplotlib
```

Python 3.9+. The package folders have no `__init__.py`, so run everything from
the repository root.

## Usage

Place the dataset under `dataset/Hexoskin_all_42/` in this layout:

```
dataset/Hexoskin_all_42/
├── user_01/
│   ├── Trip_1/            # baseline reference
│   │   ├── ecg_*.csv
│   │   ├── abd_*.csv
│   │   ├── tho_*.csv
│   │   └── acc_*.csv
│   ├── Trip_4/            # segmented and clustered
│   └── Trip_5/            # segmented and clustered
├── user_02/
└── ...
```

Folders must start with `user_` and `Trip_`. Within a trip folder, the first CSV
whose filename starts with `ecg`, `abd`, `tho` or `acc` is used. Expected
columns: `ECG_1`, `rsp_abd`, `rsp_tho`, and `acc_x`/`acc_y`/`acc_z`. A user
without `Trip_1` is skipped, since there would be no baseline to compare
against. The dataset is not included in this repository.

Run:

```bash
python main.py
```

Paths and trip roles are set at the top of `main()`:

```python
base_dir  = "dataset/Hexoskin_all_42"
ref_trip  = "Trip_1"              # baseline
seg_trips = ["Trip_4", "Trip_5"]  # segmented
```

### Outputs

`outputs/` receives two arrays per modality, pooled over every user and trip:

```
outputs/
├── ecg_class0.npy   ├── abd_class0.npy   ├── tho_class0.npy   ├── acc_class0.npy
└── ecg_class1.npy   └── abd_class1.npy   └── tho_class1.npy   └── acc_class1.npy
```

Each is `[n_segments, 2]` — column 0 is the segment mean, column 1 its sample
entropy.

### Plots

Plotting helpers live in `utils/plot_visualization.py` and are called from
`main.py` as commented-out blocks; uncomment the ones you want.

| Function                   | Shows                                               |
|----------------------------|-----------------------------------------------------|
| `plot_preprocessed_signal` | raw vs. filtered signal                             |
| `plot_segmentation`        | segment boundaries over the signal                  |
| `plot_feature_clusters`    | segments in mean/entropy space, coloured by cluster |
| `plot_centroids`           | baseline windows and centroid vs. segment centroids |
