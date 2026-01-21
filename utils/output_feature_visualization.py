import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

def plot_raw_feature_space(class0, class1, title, modality, save_dir):
    plt.figure(figsize=(6, 5))
    plt.scatter(class0[:, 0], class0[:, 1], alpha=0.5, label="Class 0 (Normal)")
    plt.scatter(class1[:, 0], class1[:, 1], alpha=0.5, label="Class 1 (Stress)")
    plt.xlabel("Mean")
    plt.ylabel("Sample Entropy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/{modality}_raw_feature_space.png")
    plt.show()


def plot_pca(class0, class1, title, modality, save_dir):
    X = np.vstack([class0, class1])
    y = np.array([0]*len(class0) + [1]*len(class1))

    X = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(6, 5))
    plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], alpha=0.5, label="Class 0")
    plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], alpha=0.5, label="Class 1")

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/{modality}_pca.png")
    plt.show()


def plot_tsne(class0, class1, title, modality, save_dir, perplexity=30):
    X = np.vstack([class0, class1])
    y = np.array([0]*len(class0) + [1]*len(class1))

    X = StandardScaler().fit_transform(X)

    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(X)//3),
        random_state=42,
        init="pca"
    )
    X_tsne = tsne.fit_transform(X)

    plt.figure(figsize=(6, 5))
    plt.scatter(X_tsne[y == 0, 0], X_tsne[y == 0, 1], alpha=0.6, label="Class 0")
    plt.scatter(X_tsne[y == 1, 0], X_tsne[y == 1, 1], alpha=0.6, label="Class 1")

    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/{modality}_tsne.png")
    plt.show()

