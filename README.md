# ProGenAT

A protein sequence generative model using a hyperbolic (Poincaré disk) Variational Autoencoder with an adversarial training objective. The latent space lives on a Poincaré ball manifold, enabling hierarchical structure to emerge naturally from sequence data.

## Architecture

- **VAE backbone**: Poincaré VAE (wrapped normal posterior, Riemannian normal prior) via [pythae](https://github.com/clementchadebec/benchmark_VAE)
- **Adversarial regularization**: Discriminator and generator heads trained jointly with the VAE
- **Training framework**: PyTorch Lightning with DDP support
- **Sequence encoding**: One-hot encoded amino acid sequences (alphabet: `-ACDEFGHIKLMNPQRSTVWY`)

## File Structure

```
ProGenAT/
├── train.py              # Model definition + training script
├── inference.py          # Load a trained model; embed, analyze, and decode sequences
├── sampler.py            # Metropolis-Hastings latent space sampler
├── utils/
│   ├── __init__.py
│   └── seqload.py        # Fast sequence file I/O (supports bzip2)
└── analysis/
    ├── log_reg.py        # Logistic regression classifier on latent embeddings
    ├── annotator.py      # 3D scatter plot of annotated latent points
    └── boundary_sampler.py  # Gaussian sampler constrained to a learned decision boundary
```

## Key Hyperparameters (in `train.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LATENT_DIM` | 5 | Dimensionality of the Poincaré latent space |
| `BATCH_SIZE` | 400 | Per-replica batch size |
| `LEARNING_RATE` | 2e-5 | VAE learning rate (adversarial uses LR/10) |
| `curvature` | 1.0 | Curvature of the Poincaré ball |
| `EPOCHS` | 3500 | Training epochs |

## Data Format

Sequences are plain text files with one sequence per line (whitespace-separated ID optional). Supports bzip2 compression. The training script expects a dataset split at:

```
data/
  train_<name>   # training sequences
  val_<name>     # validation sequences
  test_<name>    # test sequences
```

Update the `dataset_name` variable in `train.py` to point to your split.

## Usage

**Training:**
```bash
python train.py
```

**Inference / embedding:**
```bash
python inference.py
```


## Dependencies

```
torch
pytorch-lightning
pythae
torchmetrics
torch-optimizer
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
plotly
typer
tqdm
```
