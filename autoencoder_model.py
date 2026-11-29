###### Supervised Denoising Autoencoder Implementation ######

# References for learning how to build a denoising autoencoder: 
# https://www.geeksforgeeks.org/machine-learning/denoising-autoencoders-in-machine-learning/
# https://github.com/mortezamg63/Supervised-autoencoder/blob/main/SAE_SUSY.py
# https://www.geeksforgeeks.org/deep-learning/batch-normalization-implementation-in-pytorch/

from torch import nn, optim

class SupervisedAutoencoder(nn.Module):
    def __init__(self, input_features, hidden_dim1, latent_dim, DArate) -> None:
        """
        Initialize layers for supervised denoising autoencoder model.

        Parameters
        ----------
        input_features
            The number of input features in the data.
        hidden_dim
            The number of neurons for the hidden layer.
        latent_dim
            The number of neurons for the bottleneck layer.
        DArate
            The rate of dropout.
        """
        super().__init__()
        # encoder layers
        self.dense_enc1 = nn.Linear(input_features, hidden_dim1)
        self.dropout_enc = nn.Dropout(p=DArate)
        self.batch_norm_enc = nn.BatchNorm1d(hidden_dim1)
        self.dense_enc2 = nn.Linear(hidden_dim1, latent_dim)

        # decoder layers
        self.dense_dec1 = nn.Linear(latent_dim, hidden_dim1)
        self.batch_norm_dec = nn.BatchNorm1d(hidden_dim1)
        self.dense_dec2 = nn.Linear(hidden_dim1, input_features)

        # activation function
        self.lrelu = nn.LeakyReLU()

        # disease status classification layer: gives probs for each of the classes
        self.classifier = nn.Linear(latent_dim, 2)


    def forward(self, x):
        """Complete forward pass of model."""
        # encoding: linear -> batch norm -> activation -> dropout -> linear -> activation
        enc1 = self.batch_norm_enc(self.dense_enc1(x))
        enc1 = self.dropout_enc(self.lrelu(enc1))
        enc2 = self.lrelu(self.dense_enc2(enc1))

        # decoding: linear -> batch norm -> activation -> reconstructed input
        dec1 = self.batch_norm_dec(self.dense_dec1(enc2))
        dec1 = self.lrelu(dec1)
        recon_x = self.dense_dec2(dec1) # the reconstructed input

        # classification: get the raw logits
        cl1_logits = self.classifier(enc2)

        return cl1_logits, recon_x