import os
import math
import numpy as np
import pandas as pd
from pytorch_lightning import Callback
from utils.seqload import loadSeqs
from scipy.stats import gaussian_kde
import seaborn as sns
import seaborn as sns
colors = sns.color_palette('pastel')
from matplotlib import pyplot as plt

import torch
torch.set_float32_matmul_precision('high')
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.parametrizations import spectral_norm
import pytorch_lightning as L
from torch.utils.data import DataLoader

from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.classification import Accuracy
from torchmetrics.classification import BinaryAccuracy

from pythae.models import PoincareVAE, PoincareVAEConfig
from pythae.models.nn import BaseEncoder, BaseDecoder
from pythae.models.base.base_utils import ModelOutput
from pythae.models.pvae.pvae_utils import PoincareBall
from pythae.samplers import GaussianMixtureSampler, GaussianMixtureSamplerConfig
from pytorch_lightning.strategies.ddp import DDPStrategy

class MyDataModule(L.LightningDataModule):
    def __init__(self, batch_size, seq_depth):
        super(MyDataModule, self).__init__()
        self.seq_depth = seq_depth
        self.batch_size = batch_size

    class SeqDataset(torch.utils.data.Dataset):
        def __init__(self, seqs, seq_depth):
            self.seq_depth = seq_depth
            self.model_in = seqs

        def __len__(self):
            return self.model_in.shape[0]

        def __getitem__(self, idx):
            ds = torch.unsqueeze(torch.from_numpy(self.model_in[idx]), 0).long()
            ds_onehot = F.one_hot(ds, num_classes=self.seq_depth).type(torch.FloatTensor)
            ds_onehot = torch.squeeze(ds_onehot, dim=0)
            return ds_onehot, ds_onehot

    def set_data(self, data):
        self.data = data

    def setup(self, stage):
        # Assign train/val datasets for use in dataloaders
        if stage == 'fit':
            self.train_set = self.SeqDataset(self.data['train'], self.seq_depth)
            self.val_set = self.SeqDataset(self.data['valid'], self.seq_depth)
        if stage == 'test':
            self.test_set = self.SeqDataset(self.data['test'], self.seq_depth)

    def train_dataloader(self):
        return DataLoader(self.train_set, self.batch_size, shuffle=True, drop_last=True,
                          num_workers=2, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, self.batch_size, shuffle=False, num_workers=2,
                          persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_set, self.batch_size, shuffle=False)

# Layers
class RiemannianLayer(nn.Module):
    def __init__(self, in_features, out_features, manifold, over_param, weight_norm):
        super(RiemannianLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        self._weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.over_param = over_param
        self.weight_norm = weight_norm
        self._bias = nn.Parameter(torch.Tensor(out_features, 1))
        self.reset_parameters()

    @property
    def weight(self):
        return self.manifold.transp0(self.bias, self._weight) # weight \in T_0 => weight \in T_bias

    @property
    def bias(self):
        if self.over_param:
            return self._bias
        else:
            return self.manifold.expmap0(self._weight * self._bias) # reparameterisation of a point on the manifold

    def reset_parameters(self):
        nn.init.kaiming_normal_(self._weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self._weight)
        bound = 4 / math.sqrt(fan_in)
        nn.init.uniform_(self._bias, -bound, bound)
        if self.over_param:
            with torch.no_grad(): self._bias.set_(self.manifold.expmap0(self._bias))

class GeodesicLayer(RiemannianLayer):
    def __init__(self, in_features, out_features, manifold, over_param=False, weight_norm=False):
        super(GeodesicLayer, self).__init__(in_features, out_features, manifold, over_param, weight_norm)

    def forward(self, input):
        input = input.unsqueeze(0)
        input = input.unsqueeze(-2).expand(*input.shape[:-(len(input.shape) - 2)], self.out_features, self.in_features)
        res = self.manifold.normdist2plane(input, self.bias, self.weight,
                                               signed=True, norm=self.weight_norm)
        return res
    
# Model
class Encoder(BaseEncoder):
    def __init__(self, args,
                 activation=nn.ELU, device=None):
        super(Encoder, self).__init__()
        '''
        Use nn.ModuleList if you want to generate a variable number of layers
        and apply them manually in a for loop inside the forward pass
        '''
        # self.linear_layers = nn.ModuleList([for _ in range(num_layers)])
        self.manifold = PoincareBall(dim=args.latent_dim, c=args.curvature)
        self.enc = nn.Sequential(
            spectral_norm(nn.Linear(math.prod(args.input_dim), 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
        )

        self.fc21 = spectral_norm(nn.Linear(200, args.latent_dim))
        self.fc22 = spectral_norm(nn.Linear(200, args.latent_dim))

        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier/Glorot initialization
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                
    def forward(self, x):
        e = self.enc(x.reshape(x.shape[0], -1))
        mu = self.fc21(e)
        mu = self.manifold.expmap0(mu)
        return ModelOutput(
            embedding=mu,
            log_covariance=torch.log(F.softplus(self.fc22(e)) + 1e-5), # expects log_covariance
            log_concentration=torch.log(F.softplus(self.fc22(e)) + 1e-5) # for Riemannian Normal

        )
    
### Define paper decoder network
class Decoder(BaseDecoder):
    """ First layer is a Hypergyroplane followed by usual decoder """
    def __init__(self, args,
                 activation=nn.ELU):
        super(Decoder, self).__init__()
        self.input_dim = args.input_dim
        self.manifold = PoincareBall(dim=args.latent_dim, c=args.curvature)
        self.dec = nn.Sequential(
            GeodesicLayer(args.latent_dim, 200, self.manifold),
            activation(),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Linear(200, math.prod(self.input_dim)),
        )
        self.activation_out = nn.Softmax(dim=-1)
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier/Glorot initialization
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
    def forward(self, z):
        out = self.dec(z).reshape((z.shape[0],) + self.input_dim)  # reshape data
        out = self.activation_out(out)
        return ModelOutput(
            reconstruction=out
        )



class Discriminator(nn.Module):
    def __init__(self, intput_shape,
                 activation=nn.ELU, device=None):
        super(Discriminator, self).__init__()
        '''
        Use nn.ModuleList if you want to generate a variable number of layers
        and apply them manually in a for loop inside the forward pass
        '''
        # self.linear_layers = nn.ModuleList([for _ in range(num_layers)])
        layers = [
            nn.Linear(math.prod(intput_shape), 200),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),

            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(200, 200)),
            activation(),
            nn.BatchNorm1d(200),

            nn.Linear(200, 1)
        ]
        self.enc = nn.Sequential(
            *layers
        )

    def forward(self, x):
        return self.enc(x.reshape(x.shape[0], -1))



class ProGenAT(L.LightningModule):
    def __init__(self, input_shape,
               latent_dim,
               vae_learning_rate=1e-4,
               adv_learning_rate=1e-5,
               curvature=0.6,
               posterior='wrapped_normal',
               prior='riemannian_normal',
               cov_loss_weight=1):
        
        super(ProGenAT, self).__init__()
        self.input_shape = input_shape
        self.vae_learning_rate = vae_learning_rate
        self.adv_learning_rate = adv_learning_rate
        self.cov_loss_weight = cov_loss_weight
        self.curvature = curvature
        model_config = PoincareVAEConfig(
            input_dim=input_shape,
            latent_dim=latent_dim,
            reconstruction_loss="bce",
            prior_distribution=prior,
            posterior_distribution=posterior,
            curvature=curvature
        )
        self.mse_fn = torch.nn.MSELoss()
        self.pvae = PoincareVAE(
            model_config=model_config,
            encoder=Encoder(model_config),
            decoder=Decoder(model_config)
        )
        # self.distance_coeff = nn.Parameter(
        #     torch.zeros(1), requires_grad=True
        # ) # did not work to scale
        self.discriminator = Discriminator(input_shape)
        self.metric = MulticlassAccuracy(num_classes=input_shape[1],
                                          average='micro')
        self.accuracy_mc_fn = Accuracy(task="multiclass", num_classes=input_shape[1])
        self.accuracy_binary_fn = BinaryAccuracy(threshold=0.5)
        self.rec_fn = nn.CrossEntropyLoss()
        self.automatic_optimization = False
        self.save_hyperparameters()


    def euclidian_distance(self, u):
        # Reshape x to treat each (L, M) sequence as a single point in L*M dimensional space
        # New shape of x will be (B, L*M)
        u_flat = u.view(u.shape[0], -1)

        return torch.cdist(u_flat, u_flat, 2)
    
    def pairwise_hamming_distance(self, points):
        # Get the indices of the max values (categories) along the last dimension
        sequences = torch.argmax(points, dim=-1)

        # Find positions where both sequences have non-zero elements
        # non_zero_mask = sequences.unsqueeze(1).expand(-1, sequences.size(0), -1) * \
        #                 sequences.unsqueeze(0).expand(sequences.size(0), -1, -1)

        # Calculate the pairwise differences (broadcasted)
        pairwise_diff = sequences.unsqueeze(1) != sequences.unsqueeze(0)

        # Calculate the Hamming distance only where both elements are non-zero
        # hamming_distance = pairwise_diff * non_zero_mask

        # Sum over the last dimension to get the total difference for each pair
        distance_matrix = torch.count_nonzero(pairwise_diff, dim=-1)
        return distance_matrix/1.0
    
    def poincare_distance(self, u):
        pball = self.pvae.encoder.manifold
        distance_matrix = pball.dist(u.unsqueeze(1), u)
        return distance_matrix

    # Function to compute pair-wise distances
    def pairwise_distances(self, points, distance_func):
        return distance_func(points)

    def correlation_loss(self, poincare_dists, euclidean_dists):
        # Flatten the distance matrices
        x = poincare_dists.view(-1)
        y = euclidean_dists.view(-1)

        # Compute means
        mean_x = torch.mean(x)
        mean_y = torch.mean(y)

        # Compute covariance and variances
        covariance = torch.nanmean((x - mean_x) * (y - mean_y))
        variance_x = torch.nanmean((x - mean_x) ** 2)
        variance_y = torch.nanmean((y - mean_y) ** 2)

        # Pearson's correlation coefficient
        correlation = covariance / (torch.sqrt(variance_x) * torch.sqrt(variance_y) + 1e-6)

        # Since we want to maximize correlation, minimize the negative correlation
        return -correlation*2
    
    def forward(self, x):
        return self.pvae({'data': x})

    def discriminator_loss_fn(self, real_seq, fake_seq):
        real_loss = torch.nanmean(real_seq, dim=1)
        fake_loss = torch.nanmean(fake_seq, dim=1)
        return torch.nanmean(fake_loss - real_loss)

    def generator_loss_fn(self, fake_seq):
        return -torch.nanmean(fake_seq)
    

    def compute_cov_loss(self, labels, predictions):
        preds_cov = torch.cov(torch.flatten(predictions, start_dim=1))
        gt_cov = torch.cov(torch.flatten(labels, start_dim=1))
        per_pos_loss = self.mse_fn(gt_cov, preds_cov)
        return per_pos_loss*self.cov_loss_weight

    def training_step(self, batch, batch_idx):
        input, target_seq = batch
        batch_size = input.shape[0]
        vae_optimizer, gan_optimizer = self.optimizers()
        euclidian_distances = self.pairwise_distances(input, self.pairwise_hamming_distance)
        # Backward pass
        gan_optimizer.zero_grad()

        real_label = torch.ones((batch_size, 1), device=self.device)
        fake_label = torch.zeros((batch_size, 1), device=self.device)

        outputs = self(input)
        ##########################
        # Optimize GAN #
        ##########################
        
        real_prob = self.discriminator(input)
        fake_prob = self.discriminator(outputs.recon_x)

        disc_loss = self.discriminator_loss_fn(real_prob, fake_prob)
        gen_loss = self.generator_loss_fn(fake_prob)
        gan_loss = disc_loss + gen_loss

        real_acc = self.accuracy_binary_fn(real_prob, real_label)
        fake_acc = self.accuracy_binary_fn(fake_prob, fake_label)
        disc_acc = (real_acc+fake_acc)/2

        self.manual_backward(gan_loss)
        self.clip_gradients(gan_optimizer, gradient_clip_val=0.1, gradient_clip_algorithm="norm")
        gan_optimizer.step()


        ######################
        # Optimize VAE #
        ######################
        for it in range(15):
            if it % 5 != 2:
                vae_optimizer.zero_grad()
                embeddings = self.pvae.encoder(input).embedding
                embedding_distances = self.pairwise_distances(embeddings, self.poincare_distance)#  * self.distance_coeff
                # Ensure distances are non-negative
                embedding_distances = torch.relu(embedding_distances)
                euclidian_distances = torch.relu(euclidian_distances)
                dist_loss = self.correlation_loss(embedding_distances, euclidian_distances)
                self.manual_backward(dist_loss)
                vae_optimizer.step()
            else:
                vae_optimizer.zero_grad()
                outputs = self(input)
                loss_vae = outputs.loss
                covars_loss = self.compute_cov_loss(target_seq, outputs.recon_x)
                self.manual_backward(loss_vae + covars_loss)
                vae_optimizer.step()

    
    
        acc = self.accuracy_mc_fn(torch.argmax(outputs.recon_x, dim=-1),
                             torch.argmax(target_seq, dim=-1))
        
        self.log_dict({
            'train_elbo_loss': outputs.loss,
            'train_vae_acc': acc,
            'train_embed_dist_loss': dist_loss,
            'train_disc_loss': disc_loss,
            'train_gen_loss': gen_loss,
            'train_disc_acc': disc_acc,
            'train_cov_loss': covars_loss,
        }, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        input, target_seq = batch
        batch_size = input.shape[0]
        real_label = torch.ones((batch_size, 1), device=self.device)
        fake_label = torch.zeros((batch_size, 1), device=self.device)
        euclidian_distances = self.pairwise_distances(input, self.pairwise_hamming_distance)
        with torch.no_grad():
            outputs = self(input)
            # GAN Forward Discriminator
            real_prob = self.discriminator(input)
            fake_prob = self.discriminator(outputs.recon_x)

            disc_loss = self.discriminator_loss_fn(real_prob, fake_prob)
            gen_loss = self.generator_loss_fn(fake_prob)

            real_acc = self.accuracy_binary_fn(real_prob, real_label)
            fake_acc = self.accuracy_binary_fn(fake_prob, fake_label)
            disc_acc = (real_acc + fake_acc) / 2


            # model parameters for VAE
            loss_vae = outputs.loss
            embeddings = self.pvae.encoder(input).embedding
            embedding_distances = self.pairwise_distances(embeddings, self.poincare_distance)# * self.distance_coeff

            # Ensure distances are non-negative
            embedding_distances = torch.relu(embedding_distances)
            euclidian_distances = torch.relu(euclidian_distances)

            dist_loss = self.correlation_loss(embedding_distances, euclidian_distances)
            # dist_loss = self.rank_loss(embedding_distances, euclidian_distances)
            # Compute dist_loss with added stability
            # dist_loss = torch.mean(torch.sum((embedding_distances - euclidian_distances)**2, 1)) * 10
            covars_loss = self.compute_cov_loss(target_seq, outputs.recon_x)
            acc = self.accuracy_mc_fn(torch.argmax(outputs.recon_x, dim=-1),
                                torch.argmax(target_seq, dim=-1))
        self.log_dict({
            'val_elbo_loss': loss_vae,
            'val_vae_acc': acc,
            'val_embed_dist_loss': dist_loss,
            'val_disc_loss': disc_loss,
            'val_gen_loss': gen_loss,
            'val_disc_acc': disc_acc,
            'val_cov_loss': covars_loss,
        }, prog_bar=False)

    def configure_optimizers(self):
      vae_optimizer = torch.optim.Adam(self.pvae.parameters(), lr=self.vae_learning_rate)
      gan_optimizer = torch.optim.Adam(self.parameters(), lr=self.adv_learning_rate)
      # vae_scheduler = torch.optim.lr_scheduler.ExponentialLR(enc_optimizer,
      #                                                        gamma=self.gamma)
      # disc_scheduler = torch.optim.lr_scheduler.ExponentialLR(enc_optimizer,
      #                                                        gamma=self.gamma)
      return [vae_optimizer, gan_optimizer], []#, [enc_scheduler, dec_optimizer]


class MetricTracker(Callback):
    def __init__(self):
        self.collection = {}
        for k in ['elbo_loss', 'vae_acc', 'disc_loss', 'gen_loss', 'disc_acc', 'cov_loss', 'embed_dist_loss']:
            self.collection[f'train_{k}'] = []
            self.collection[f'val_{k}'] = []


    def on_train_epoch_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        history = trainer.logged_metrics
        for k in history.keys():
            self.collection[k].append(history[k].cpu().detach().numpy())

    def on_validation_epoch_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        history = trainer.logged_metrics
        for k in history.keys():
            self.collection[k].append(history[k].cpu().detach().numpy())

def pairwise_hamming_distance_v2(points):
    num_points = points.shape[0]
    sequences = np.argmax(points, axis=-1)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = np.count_nonzero(sequences[i] != sequences[j])
            distance_matrix[j, i] = distance_matrix[i, j]
    
    return distance_matrix

def scatter(m1,m2, pname, y_axis_label='Phylogenetic tree Distances', save_path =""):
    
    m1_upper = m2[np.triu_indices_from(m2, k=1)]
    m2_upper = m1[np.triu_indices_from(m1, k=1)]

    xy = np.vstack([m1_upper, m2_upper])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = m1_upper[idx], m2_upper[idx], z[idx]
    # Creating the scatter plot
    plt.scatter(x, y, c=z, s=3, cmap='jet')
    plt.plot(np.unique(x), np.poly1d(np.polyfit(x, y, 1))(np.unique(x)), c='black')
    # Adding labels and title
    plt.ylabel('Embedding distances in *AE')
    plt.xlabel(y_axis_label)
    # plt.xlabel('Distances in Hamming')
    # plt.ylabel('Distances from Lisa')
    plt.title(f'Scatter Plot of {pname}')
    plt.grid(True)
    m_save_path = f'{save_path}'
    if not os.path.exists(m_save_path):
        os.makedirs(m_save_path)
    plt.savefig(f'{m_save_path}/{pname}.png')
    plt.close()

def poincare_distance(u, v, c= 1.0):
    """
    Calculate Riemannian distance in the Poincaré ball model.
    Handles numerical stability issues.
    """
    uv_norm_sq = np.linalg.norm(u - v) ** 2
    u_norm_sq = np.linalg.norm(u) ** 2
    v_norm_sq = np.linalg.norm(v) ** 2
    numerator = 2 * c * uv_norm_sq
    denominator = (1 - c * u_norm_sq) * (1 - c * v_norm_sq)
    return np.arccosh(1 + numerator / denominator)

def hyperbolic_distance_matrix(points, curvature):
    """Create a pairwise hyperbolic distance matrix for a list of points in n-dimensional space."""
    num_points = len(points)
    distance_matrix = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(i+1, num_points):
            distance_matrix[i, j] = poincare_distance(points[i], points[j], c=curvature)
            distance_matrix[j, i] = distance_matrix[i, j]
    # distance_matrix /= np.max(distance_matrix)
    return distance_matrix


def main():
    # Constants
    ALPHA = "-ACDEFGHIKLMNPQRSTVWY"
    SEQ_DEPTH = len(ALPHA)
    ONE_HOT = np.eye(SEQ_DEPTH)
    ROOT_PATH = "."
    DATA_FOLDER = "data"
    train_sequences_file_name = "train_sequences.2"
    valid_sequences_file_name = "val_sequences.2"
    # train_sequences_file_name = "train_newVoelz_split0.8"
    # valid_sequences_file_name = "val_newVoelz_split0.1"
    # train_sequences_file_name = "train_PF00069uniprot_filtered0.2"
    # valid_sequences_file_name = "val_PF00069uniprot_filtered0.2"
    # enable_lisa_inference = False
    dataset_name = train_sequences_file_name.split("_")[1]

    # Read the data
    train_seqs = loadSeqs(ROOT_PATH + os.path.sep + DATA_FOLDER + os.path.sep + train_sequences_file_name)[0].astype("int64")
    val_seqs = loadSeqs(ROOT_PATH + os.path.sep + DATA_FOLDER + os.path.sep + valid_sequences_file_name)[0].astype("int64")

    print(f"Data shape: {train_seqs.shape} {val_seqs.shape}")
    print(f"Data type: {train_seqs.dtype} {val_seqs.dtype}")
    SEQ_LEN = train_seqs.shape[-1]
    # Hyperparameters
    LATENT_DIM = 5
    BATCH_SIZE = 400 # This is batch_size per replica. Best performance we got was using global batch size of 400
    EPOCHS = 3500 # changed from 3500 to 1
    LEARNING_RATE = 2e-5
    curvature = 1.0
    COV_LOSS_WEIGHT = BATCH_SIZE * SEQ_LEN
    PRIOR = 'riemannian_normal'
    POSTERIOR='wrapped_normal'

    VERSION = f"[torch][Adam]ProGenAT-DATASET-{dataset_name}-E{EPOCHS}-Prior-{PRIOR}-Post-{POSTERIOR}-Curv{curvature}-LD{LATENT_DIM}-LR{LEARNING_RATE}_BS-{BATCH_SIZE}_CLW{COV_LOSS_WEIGHT}_v4.96"
    model_save_dir = f"./models/{VERSION}/"
    results_save_dir = f"./results/{VERSION}/"
    print("##################################################")
    print("##################################################")
    print("version:", VERSION)
    print("##################################################")
    print("##################################################")
    for dir in [model_save_dir, results_save_dir]:
        if not os.path.exists(dir):
            os.makedirs(dir)

    torch.cuda.empty_cache()
    metric_tracker = MetricTracker()
    dm = MyDataModule(BATCH_SIZE, SEQ_DEPTH)
    dm.set_data(data={'train': train_seqs, 'valid': val_seqs})
    dm.setup(stage='fit')


    lightning_model = ProGenAT(
        input_shape=(SEQ_LEN, SEQ_DEPTH),
        latent_dim=LATENT_DIM,
        vae_learning_rate=LEARNING_RATE,
        adv_learning_rate=LEARNING_RATE/10,
        curvature=curvature,
        posterior=POSTERIOR,
        prior=PRIOR,
        cov_loss_weight=COV_LOSS_WEIGHT,
    )

    trainer = L.Trainer(
        max_epochs=EPOCHS,
        enable_checkpointing=True,
        enable_progress_bar=True,
        # num_sanity_val_steps=0,
        strategy = DDPStrategy(find_unused_parameters=True),
        callbacks=[
            # L.callbacks.EarlyStopping(
            #     'val_loss',
            #     verbose=True,
            #     patience=10,
            # ),
            metric_tracker,
            L.callbacks.ModelCheckpoint(dirpath=model_save_dir, monitor='val_elbo_loss'),
        ]
    )
    trainer.fit(lightning_model, dm)

    # Accessing training and validation loss
    history = metric_tracker.collection
    """## Plot"""
    fig = plt.figure(figsize=(12, 22))
    # red dashes, blue squares and green triangles
    num_plots = 7
    effective_epochs = len(history['train_elbo_loss'])
    plt.subplot(num_plots, 1, 1)
    plt.title("ELBO Loss")
    plt.plot(range(effective_epochs), history['train_elbo_loss'])
    plt.plot(range(effective_epochs), history['val_elbo_loss'][:-1])
    plt.subplot(num_plots, 1, 2)
    plt.title("VAE Acc")
    plt.plot(range(effective_epochs), history['train_vae_acc'])
    plt.plot(range(effective_epochs), history['val_vae_acc'][:-1])
    plt.subplot(num_plots, 1, 3)
    plt.title("Disc. Loss")
    plt.plot(range(effective_epochs), history['train_disc_loss'])
    plt.plot(range(effective_epochs), history['val_disc_loss'][:-1])
    plt.subplot(num_plots, 1, 4)
    plt.title("Generative loss")
    plt.plot(range(effective_epochs), history['train_gen_loss'])
    plt.plot(range(effective_epochs), history['val_gen_loss'][:-1])
    plt.subplot(num_plots, 1, 5)
    plt.title("Disc. Acc")
    plt.plot(range(effective_epochs), history['train_disc_acc'])
    plt.plot(range(effective_epochs), history['val_disc_acc'][:-1])
    plt.subplot(num_plots, 1, 6)
    plt.title("Covars Loss")
    plt.plot(range(effective_epochs), history['train_cov_loss'])
    plt.plot(range(effective_epochs), history['val_cov_loss'][:-1])
    plt.subplot(num_plots, 1, 7)
    plt.title("Embedding Dist Loss")
    plt.plot(range(effective_epochs), history['train_embed_dist_loss'])
    plt.plot(range(effective_epochs), history['val_embed_dist_loss'][:-1])
    plt.savefig(results_save_dir + f"LearningCurve-{VERSION}.png")
    # plt.show()
    plt.close()
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    lightning_model = lightning_model.to(device=device)
    trained_model = lightning_model.pvae.to(device=device)
    lightning_model.eval()
    trained_model.eval()
    trained_model.encoder.eval()

    val_seqs_oh = ONE_HOT[val_seqs]
    val_seqs_oh_less = val_seqs_oh[:200]
    
    torch_val_seqs = torch.from_numpy(val_seqs_oh_less).to(device=device, dtype=torch.float32)
    mu = trained_model.encoder(torch_val_seqs).embedding.cpu().detach().numpy()
    hamming_dist = pairwise_hamming_distance_v2(val_seqs_oh_less) 
    hyperDistZ = hyperbolic_distance_matrix(mu, curvature)
    scatter(hyperDistZ, hamming_dist, f"Emb_vs_Hamm", y_axis_label='Hamming distances', save_path=f"{results_save_dir}")

    # # Load model
    # last_training = sorted(os.listdir(model_save_dir))[-1]
    # lightning_model = ProGenAT.load_from_checkpoint(model_save_dir + last_training)

    # Visualize latent space

    train_val_seqs_oh = ONE_HOT[np.vstack([train_seqs, val_seqs])]
    val_seqs_oh = ONE_HOT[val_seqs]
    torch_val_seqs = torch.from_numpy(val_seqs_oh).to(device=device, dtype=torch.float32)
    mu = trained_model.encoder(torch_val_seqs).embedding.cpu().detach().numpy()

    # Save latent space embeddings as CSV
    df = pd.DataFrame(mu)
    df.to_csv(results_save_dir + f'LatentSpace-{VERSION}.csv', index=False)

    fig = plt.figure(figsize=(12,12))
    r = np.max(np.abs(mu))
    counter = 0
    for z1 in range(LATENT_DIM):
        print('Var z{}: {}'.format(z1, np.var(mu[:, z1])))
        for z2 in range(z1+1,LATENT_DIM):
            counter += 1
            fig.add_subplot(LATENT_DIM-1,LATENT_DIM-1,counter)

            plt.scatter(mu[:, z2], mu[:, z1],
                # c=label,
                # cmap=DarkBlue
                )

            plt.xlim(-r,r)
            plt.ylim(-r,r)

            fs = 26
            if LATENT_DIM <= 7:
                fs *= 2
            if z1 == 0:
                plt.xlabel('$z_{{{}}}$'.format(z2), fontsize=fs, labelpad=fs/2)
                plt.gca().xaxis.set_label_position('top')
            if z2 == LATENT_DIM -1:
                plt.ylabel('$z_{{{}}}$'.format(z1), fontsize=fs)
                plt.gca().yaxis.set_label_position('right')

            plt.xticks([])
            plt.yticks([])
        counter += z1+1

    plt.subplots_adjust(right=0.92, bottom=0.01, left=0.01, top=0.92)
    

    # cb = plt.colorbar()
    # loc = np.arange(0, max(label), max(label) / float(len(colors)))
    # cb.set_ticks(loc)
    # cb.set_ticklabels([f'{i}' for i in range(10)])
    plt.tight_layout()
    plt.savefig(results_save_dir + f'LatentSpace-{VERSION}.png')
    # plt.show()


    NUM_SAMPLES_TO_GENERATE = 10000
    gmm_sampler_config = GaussianMixtureSamplerConfig(n_components=len(train_val_seqs_oh)//100)
    
    sampler = GaussianMixtureSampler(
        sampler_config=gmm_sampler_config,
        model=trained_model
    )
    sampler.fit(train_val_seqs_oh)
    brnll = sampler.sample(
        num_samples=NUM_SAMPLES_TO_GENERATE
    ).cpu().detach().numpy()

    brnll = np.clip(brnll, 1e-7, 1 - 1e-7)
    brnll = brnll / np.sum(brnll, axis=-1, keepdims=True)
    c = np.cumsum(brnll, axis=2)
    c = c/c[:,:,-1,None] # correct for fp error
    r = np.random.rand(NUM_SAMPLES_TO_GENERATE, SEQ_LEN)

    seqs = np.sum(r[:,:,None] > c, axis=2, dtype='u1')
    seqList = list()
    for seq in seqs:
        newSeq=""
        for num in seq:
            newSeq+=ALPHA[num]
        seqList.append(newSeq)
        
    with open(results_save_dir+f"gen_{VERSION}", "w") as fout:
      fout.write("\n".join(seqList))
      
    # source_file_path="/home/tun60633/metHastings/out16TipsSeqs"
    # seqs = loadSeqs(source_file_path, alpha=ALPHA)[0].astype("int64")
    # print(len(seqs))
    # seqs = ONE_HOT[seqs]
    # infer_seqs = torch.from_numpy(seqs).to(device=device, dtype=torch.float32)
    # mu = trained_model.encoder(infer_seqs).embedding.cpu().detach().numpy()
    # np.save(f"./PF00069_genEmbeddings_LD{LATENT_DIM}_metHastv4.96.npy", mu)

    # if enable_lisa_inference:
    #     # Inference Testing
    #     seqs = loadSeqs(f"../data/seqs_PF00069lisa", alpha=ALPHA)[0].astype("int64")
    #     mu = np.empty((seqs.shape[0],LATENT_DIM), dtype=float)
    #     seqs = ONE_HOT[seqs]
    #     lightning_model = lightning_model.to(device=device)
    #     trained_model = lightning_model.pvae.to(device=device)
    #     lightning_model.eval()
    #     trained_model.eval()
    #     trained_model.encoder.eval()
    #     with torch.no_grad():
    #         for idx, seq in tqdm(enumerate(seqs)):
    #             infer_seq = torch.from_numpy(np.expand_dims(seq, 0)).to(device=device, dtype=torch.float32)
    #             mu[idx] = trained_model.encoder(infer_seq).embedding.cpu().detach().numpy()
    #     print("-----------------------MU Infer---------------------")
    #     np.save(f"./embeddings/infer_out_lisa_seqs_{VERSION}.npy", mu)

    #     seqs = loadSeqs(f"../data/bifurcatingNonNeutralSeqsOnly", alpha=ALPHA)[0].astype("int64")
    #     seqs = ONE_HOT[seqs]
    #     infer_seqs = torch.from_numpy(seqs).to(device=device, dtype=torch.float32)
    #     mu = trained_model.encoder(infer_seqs).embedding.cpu().detach().numpy()
    #     print("-----------------------MU Infer---------------------")
    #     np.save(f"./embeddings/infer_non_neutral_{VERSION}.npy", mu)

    #     seqs = loadSeqs(f"../data/bifurcatingNeutralSeqsOnly", alpha=ALPHA)[0].astype("int64")
    #     seqs = ONE_HOT[seqs]
    #     infer_seqs = torch.from_numpy(seqs).to(device=device, dtype=torch.float32)
    #     mu = trained_model.encoder(infer_seqs).embedding.cpu().detach().numpy()
    #     print("-----------------------MU Infer---------------------")
    #     np.save(f"./embeddings/infer_neutral_{VERSION}.npy", mu)


if __name__ == '__main__':
    main()
    # typer.run(main)