"""
VaDE for clustering the exoplanet features. VAE with a GMM prior.
Pretrain AE, then init GMM with kmeans, then joint ELBO training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from pathlib import Path
import json
import matplotlib.pyplot as plt
from tqdm import tqdm


class VaDE(nn.Module):
    def __init__(self, input_dim, latent_dim, n_clusters, hidden_dims=None):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters

        if hidden_dims is None:
            hidden_dims = [256, 128]

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        decoder_layers = []
        dec_dims = list(reversed(hidden_dims))
        prev_dim = latent_dim
        for h_dim in dec_dims:
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim

        decoder_layers.append(nn.Linear(dec_dims[-1], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        # learnable GMM params: weights (as logits), means, log-vars
        self.pi_logits = nn.Parameter(torch.zeros(n_clusters))
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 0.1)
        self.logvar_c = nn.Parameter(torch.zeros(n_clusters, latent_dim))

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z

    def get_cluster_probs(self, z):
        """posterior p(c|z), shape (N, K)"""
        pi = F.softmax(self.pi_logits, dim=0)
        mu_c = self.mu_c
        logvar_c = self.logvar_c

        # broadcast z against the K cluster gaussians
        z_expand = z.unsqueeze(1)
        mu_expand = mu_c.unsqueeze(0)
        logvar_expand = logvar_c.unsqueeze(0)

        log_p = -0.5 * (
            self.latent_dim * np.log(2 * np.pi)
            + logvar_expand.sum(dim=2)
            + ((z_expand - mu_expand) ** 2 / torch.exp(logvar_expand)).sum(dim=2)
        )

        # responsibilities, normalised in log space
        log_p_c_z = torch.log(pi + 1e-10) + log_p
        log_p_c_z = log_p_c_z - torch.logsumexp(log_p_c_z, dim=1, keepdim=True)

        return torch.exp(log_p_c_z)

    def predict(self, x):
        """hard cluster labels"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        probs = self.get_cluster_probs(z)
        return probs.argmax(dim=1)

    def elbo_loss(self, x, x_recon, mu, logvar, z):
        """recon + KL(q(z|x) || GMM prior). returns the two terms separately."""
        batch_size = x.size(0)

        recon_loss = F.mse_loss(x_recon, x, reduction='sum') / batch_size

        # KL = E_q[log q(z|x)] - E_q[log p(z)], done via MC with the single z sample.
        # encoder posterior (diagonal gaussian)
        log_qz = -0.5 * (self.latent_dim * np.log(2 * np.pi) + logvar.sum(1)
                          + ((z - mu) ** 2 / torch.exp(logvar)).sum(1))

        # GMM prior term
        pi = F.softmax(self.pi_logits, dim=0)
        mu_c = self.mu_c
        logvar_c = self.logvar_c

        z_expand = z.unsqueeze(1)
        mu_expand = mu_c.unsqueeze(0)
        logvar_expand = logvar_c.unsqueeze(0)

        log_p_z_c = -0.5 * (
            self.latent_dim * np.log(2 * np.pi)
            + logvar_expand.sum(2)
            + ((z_expand - mu_expand) ** 2 / torch.exp(logvar_expand)).sum(2)
        )

        log_pz = torch.logsumexp(torch.log(pi + 1e-10) + log_p_z_c, dim=1)

        kl_loss = (log_qz - log_pz).mean()

        return recon_loss, kl_loss


def pretrain_autoencoder(model, X_tensor, epochs=100, lr=1e-3, batch_size=256, device='cuda'):
    """warm up encoder/decoder on reconstruction alone"""
    print("\n[phase 1] pretraining autoencoder")

    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) +
        list(model.fc_mu.parameters()) +
        list(model.fc_logvar.parameters()) +
        list(model.decoder.parameters()),
        lr=lr, weight_decay=1e-5
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)
    model.train()
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        for (batch,) in loader:
            batch = batch.to(device)
            x_recon, mu, logvar, z = model(batch)
            loss = F.mse_loss(x_recon, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item() * len(batch)

        epoch_loss /= len(dataset)
        losses.append(epoch_loss)
        scheduler.step()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs}: recon_loss = {epoch_loss:.6f}")

    return losses


def initialize_gmm(model, X_tensor, device='cuda'):
    """seed the GMM from kmeans on the pretrained latents"""
    print("\n[phase 2] init GMM via kmeans")

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(X_tensor.to(device))
        z_np = mu.cpu().numpy()

    km = KMeans(n_clusters=model.n_clusters, n_init=20, random_state=42)
    labels = km.fit_predict(z_np)

    model.mu_c.data = torch.FloatTensor(km.cluster_centers_).to(device)

    # floor the variance, tiny clusters otherwise blow up the ELBO. 1e-1 not 1e-2.
    VAR_FLOOR = 1e-1
    for k in range(model.n_clusters):
        mask = labels == k
        if mask.sum() > 1:
            var = np.clip(np.var(z_np[mask], axis=0), VAR_FLOOR, None)
            model.logvar_c.data[k] = torch.FloatTensor(np.log(var)).to(device)
        else:
            # near-empty cluster, just use the global variance
            var = np.clip(np.var(z_np, axis=0), VAR_FLOOR, None)
            model.logvar_c.data[k] = torch.FloatTensor(np.log(var)).to(device)

    # weights from cluster proportions
    unique, counts = np.unique(labels, return_counts=True)
    pi = counts / counts.sum()
    model.pi_logits.data = torch.FloatTensor(np.log(pi + 1e-10)).to(device)

    print(f"{model.n_clusters} clusters seeded from kmeans")
    print(f"sizes: {dict(zip(unique, counts))}")

    return labels


def train_vade(model, X_tensor, epochs=200, lr=1e-4, batch_size=256,
               kl_warmup=50, device='cuda'):
    """train everything jointly (encoder, decoder, GMM)"""
    print("\n[phase 3] joint vade training")

    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)
    model.train()

    history = {'recon': [], 'kl': [], 'total': []}

    for epoch in range(epochs):
        # ramp KL weight from 0 to 1 over the warmup window
        kl_weight = min(1.0, epoch / kl_warmup) if kl_warmup > 0 else 1.0

        epoch_recon = 0
        epoch_kl = 0
        n_batches = 0

        for (batch,) in loader:
            batch = batch.to(device)
            x_recon, mu, logvar, z = model(batch)
            recon_loss, kl_loss = model.elbo_loss(batch, x_recon, mu, logvar, z)

            loss = recon_loss + kl_weight * kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            n_batches += 1

        epoch_recon /= n_batches
        epoch_kl /= n_batches
        history['recon'].append(epoch_recon)
        history['kl'].append(epoch_kl)
        history['total'].append(epoch_recon + kl_weight * epoch_kl)

        scheduler.step()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs}: recon={epoch_recon:.4f}, "
                  f"kl={epoch_kl:.4f}, kl_w={kl_weight:.2f}, "
                  f"total={epoch_recon + kl_weight * epoch_kl:.4f}")

    return history


def evaluate_vade(model, X_tensor, device='cuda'):
    """latents + cluster labels. uses mu directly (no sampling) so labels are deterministic."""
    model.eval()
    with torch.no_grad():
        X_dev = X_tensor.to(device)
        mu, logvar = model.encode(X_dev)
        z = mu
        probs = model.get_cluster_probs(z)
        labels = probs.argmax(dim=1).cpu().numpy()
        z_np = z.cpu().numpy()
        mu_np = mu.cpu().numpy()
        probs_np = probs.cpu().numpy()

    return z_np, mu_np, labels, probs_np


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--suffix', type=str, default='',
                        help='Optional suffix for output files (e.g. "_seed0")')
    args = parser.parse_args()

    # pin all the seeds for reproducibility
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    DATA_DIR = Path("/data26/pascal/andrea/exo/processed")
    PLOT_DIR = Path("/home/pascal/Documents/AndreaS/exo/plots/vade")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Seed: {args.seed}, suffix: '{args.suffix}'")

    X = np.load(DATA_DIR / "features_scaled.npy")
    X_tensor = torch.FloatTensor(X)
    print(f"Data: {X.shape}")

    with open(DATA_DIR / "scaler_params.json") as f:
        params = json.load(f)
    feature_names = params['feature_names']

    INPUT_DIM = X.shape[1]
    LATENT_DIM = 10
    # k=7: more than this gives near-empty clusters at kmeans init, which destabilises the ELBO
    N_CLUSTERS = 7
    HIDDEN_DIMS = [256, 128]
    PRETRAIN_EPOCHS = 150
    TRAIN_EPOCHS = 300
    BATCH_SIZE = 256
    PRETRAIN_LR = 1e-3
    TRAIN_LR = 5e-4
    KL_WARMUP = 50

    print(f"\nHyperparameters:")
    print(f"Input dim: {INPUT_DIM}")
    print(f"Latent dim: {LATENT_DIM}")
    print(f"Clusters: {N_CLUSTERS}")
    print(f"Hidden: {HIDDEN_DIMS}")
    print(f"Pretrain: {PRETRAIN_EPOCHS} epochs, lr={PRETRAIN_LR}")
    print(f"Train: {TRAIN_EPOCHS} epochs, lr={TRAIN_LR}, KL warmup={KL_WARMUP}")

    model = VaDE(INPUT_DIM, LATENT_DIM, N_CLUSTERS, HIDDEN_DIMS)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    pretrain_losses = pretrain_autoencoder(
        model, X_tensor, epochs=PRETRAIN_EPOCHS, lr=PRETRAIN_LR,
        batch_size=BATCH_SIZE, device=device
    )

    init_labels = initialize_gmm(model, X_tensor, device=device)

    history = train_vade(
        model, X_tensor, epochs=TRAIN_EPOCHS, lr=TRAIN_LR,
        batch_size=BATCH_SIZE, kl_warmup=KL_WARMUP, device=device
    )

    print("\n--- evaluation ---")

    z_latent, mu_latent, labels_vade, cluster_probs = evaluate_vade(
        model, X_tensor, device=device
    )

    n_clusters_found = len(set(labels_vade))
    print(f"\nClusters found: {n_clusters_found}")

    if n_clusters_found >= 2:
        sil = silhouette_score(z_latent, labels_vade, sample_size=min(5000, len(z_latent)))
        ch = calinski_harabasz_score(z_latent, labels_vade)
        db = davies_bouldin_score(z_latent, labels_vade)
        print(f"Silhouette:        {sil:.4f}")
        print(f"Calinski-Harabasz: {ch:.1f}")
        print(f"Davies-Bouldin:    {db:.4f}")
    else:
        sil, ch, db = 0, 0, 999

    unique, counts = np.unique(labels_vade, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"Cluster {u}: {c} planets ({100*c/len(labels_vade):.1f}%)")

    # how confident are the assignments
    max_probs = cluster_probs.max(axis=1)
    print(f"\n  Mean cluster confidence: {max_probs.mean():.4f}")
    print(f"Median confidence: {np.median(max_probs):.4f}")
    print(f"Planets with >90% confidence: {(max_probs > 0.9).sum()} "
          f"({100*(max_probs > 0.9).mean():.1f}%)")

    # what each cluster looks like physically
    print("\n--- cluster physical characterization ---")

    df_imputed = np.load(DATA_DIR / "features_imputed.npy")
    key_cols_idx = {name: i for i, name in enumerate(feature_names)}
    key_phys = ['log_pl_bmasse', 'log_pl_rade', 'log_pl_orbper', 'pl_orbeccen',
                'log_pl_dens', 'log_st_teff', 'st_met', 'log_pl_eqt']

    for k in sorted(unique):
        mask = labels_vade == k
        print(f"\n  Cluster {k} ({mask.sum()} planets):")
        for col in key_phys:
            if col in key_cols_idx:
                vals = df_imputed[mask, key_cols_idx[col]]
                if col.startswith('log_'):
                    median_raw = 10 ** np.median(vals)
                    print(f"{col.replace('log_',''):20s}: median = {median_raw:.3g}")
                else:
                    print(f"{col:20s}: median = {np.median(vals):.3f}")

    print("\n--- plots ---")

    # P1: training curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(pretrain_losses, color='steelblue')
    axes[0].set_title('Pretrain: Reconstruction Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['recon'], label='Recon', color='steelblue')
    axes[1].plot(history['kl'], label='KL', color='coral')
    axes[1].set_title('VaDE Training: Loss Components')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history['total'], color='darkgreen')
    axes[2].set_title('VaDE Training: Total ELBO Loss')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'training_curves.png', dpi=150)
    print(f"Saved: {PLOT_DIR / 'training_curves.png'}")
    plt.close()

    # P2: UMAP of the vade latent space
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=42)
    z_umap = reducer.fit_transform(z_latent)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # colored by cluster
    scatter = axes[0].scatter(z_umap[:, 0], z_umap[:, 1],
                              c=labels_vade, cmap='tab10', alpha=0.5, s=5)
    axes[0].set_title(f'VaDE Clusters (k={n_clusters_found}, sil={sil:.3f})')
    axes[0].set_xlabel('UMAP 1')
    axes[0].set_ylabel('UMAP 2')
    plt.colorbar(scatter, ax=axes[0])

    # colored by mass
    mass_idx = key_cols_idx.get('log_pl_bmasse', 0)
    scatter = axes[1].scatter(z_umap[:, 0], z_umap[:, 1],
                              c=df_imputed[:, mass_idx], cmap='viridis', alpha=0.5, s=5)
    axes[1].set_title('Colored by log(Planet Mass)')
    axes[1].set_xlabel('UMAP 1')
    plt.colorbar(scatter, ax=axes[1])

    # colored by confidence
    scatter = axes[2].scatter(z_umap[:, 0], z_umap[:, 1],
                              c=max_probs, cmap='RdYlGn', alpha=0.5, s=5)
    axes[2].set_title('Cluster Assignment Confidence')
    axes[2].set_xlabel('UMAP 1')
    plt.colorbar(scatter, ax=axes[2])

    plt.suptitle('VaDE Latent Space (UMAP projection)', fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'vade_umap.png', dpi=150)
    print(f"Saved: {PLOT_DIR / 'vade_umap.png'}")
    plt.close()

    # P3: compare against the baselines in the baseline UMAP space
    umap_2d_baseline = np.load(DATA_DIR / "umap_2d_embedding.npy")
    import pandas as pd
    baseline_labels = pd.read_csv(DATA_DIR / "baseline_labels.csv")

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    scatter = axes[0].scatter(umap_2d_baseline[:, 0], umap_2d_baseline[:, 1],
                              c=baseline_labels['kmeans'], cmap='tab10', alpha=0.5, s=5)
    axes[0].set_title('K-Means (k=2)')
    axes[0].set_xlabel('UMAP 1')
    axes[0].set_ylabel('UMAP 2')

    scatter = axes[1].scatter(umap_2d_baseline[:, 0], umap_2d_baseline[:, 1],
                              c=baseline_labels['hdbscan'], cmap='tab20', alpha=0.5, s=5)
    axes[1].set_title('HDBSCAN (k=5)')
    axes[1].set_xlabel('UMAP 1')

    scatter = axes[2].scatter(umap_2d_baseline[:, 0], umap_2d_baseline[:, 1],
                              c=labels_vade, cmap='tab10', alpha=0.5, s=5)
    axes[2].set_title(f'VaDE (k={n_clusters_found}, sil={sil:.3f})')
    axes[2].set_xlabel('UMAP 1')

    plt.suptitle('Clustering Comparison (baseline UMAP space)', fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'comparison_baseline_umap.png', dpi=150)
    print(f"Saved: {PLOT_DIR / 'comparison_baseline_umap.png'}")
    plt.close()

    # P4: pairplot of the first 4 latent dims
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for i in range(4):
        for j in range(4):
            if i == j:
                axes[i][j].hist(z_latent[:, i], bins=50, color='steelblue',
                               alpha=0.7, edgecolor='none')
                axes[i][j].set_xlabel(f'z_{i}')
            else:
                axes[i][j].scatter(z_latent[:, j], z_latent[:, i],
                                  c=labels_vade, cmap='tab10', alpha=0.3, s=2)
                axes[i][j].set_xlabel(f'z_{j}')
                axes[i][j].set_ylabel(f'z_{i}')
            axes[i][j].tick_params(labelsize=7)
    plt.suptitle('VaDE Latent Space: First 4 Dimensions', fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'latent_pairplot.png', dpi=100)
    print(f"Saved: {PLOT_DIR / 'latent_pairplot.png'}")
    plt.close()

    print("\nsaving results")

    sfx = args.suffix
    np.save(DATA_DIR / f"vade_latent{sfx}.npy", z_latent.astype(np.float32))
    np.save(DATA_DIR / f"vade_latent_mu{sfx}.npy", mu_latent.astype(np.float32))
    np.save(DATA_DIR / f"vade_labels{sfx}.npy", labels_vade)
    np.save(DATA_DIR / f"vade_cluster_probs{sfx}.npy", cluster_probs.astype(np.float32))
    np.save(DATA_DIR / f"vade_umap_2d{sfx}.npy", z_umap.astype(np.float32))

    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparams': {
            'input_dim': INPUT_DIM,
            'latent_dim': LATENT_DIM,
            'n_clusters': N_CLUSTERS,
            'hidden_dims': HIDDEN_DIMS,
        },
        'metrics': {
            'silhouette': float(sil),
            'calinski_harabasz': float(ch),
            'davies_bouldin': float(db),
            'n_clusters_found': n_clusters_found,
            'seed': args.seed,
        },
        'history': history,
        'pretrain_losses': pretrain_losses,
    }, DATA_DIR / f"vade_model{sfx}.pt")

    print(f"saved latents, labels, probs, umap and model to {DATA_DIR}")
    print("\ndone.")
    print(f"Silhouette: {sil:.4f} (baseline HDBSCAN: 0.615 in UMAP space)")
    print(f"Clusters: {n_clusters_found}")
