"""
Supervised Denoising Autoencoder Implementation 
"""

from torch import nn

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
        self.batch_norm_enc = nn.BatchNorm1d(hidden_dim1)
        self.lrelu_enc1 = nn.LeakyReLU()
        self.dropout_enc = nn.Dropout(p=DArate)
        self.dense_enc2 = nn.Linear(hidden_dim1, latent_dim)
        self.lrelu_enc2 = nn.LeakyReLU()

        # decoder layers
        self.dense_dec1 = nn.Linear(latent_dim, hidden_dim1)
        self.batch_norm_dec = nn.BatchNorm1d(hidden_dim1)
        self.lrelu_dec = nn.LeakyReLU()
        self.dense_dec2 = nn.Linear(hidden_dim1, input_features)

        # disease status classification layer: gives probs for each of the classes
        self.classifier = nn.Linear(latent_dim, 2)


    def forward(self, x):
        """Complete forward pass of model."""
        # encoding: linear -> batch norm -> activation -> dropout -> linear -> activation
        enc1 = self.batch_norm_enc(self.dense_enc1(x))
        enc1 = self.dropout_enc(self.lrelu_enc1(enc1))
        enc2 = self.lrelu_enc2(self.dense_enc2(enc1))

        # decoding: linear -> batch norm -> activation -> reconstructed input (linear)
        dec1 = self.batch_norm_dec(self.dense_dec1(enc2))
        dec1 = self.lrelu_dec(dec1)
        recon_x = self.dense_dec2(dec1) # the reconstructed input

        # classification: get the raw logits
        cl1_logits = self.classifier(enc2)

        return cl1_logits, recon_x


# a wrapper of SupervisedAutoencoder that only returns the logits and not reconstructed input, needed for SHAP
class WrappedAutoencoder(nn.Module):
    def __init__(self, model):
        """A wrapper of SupervisedAutoencoder that only returns the logits and 
        not reconstructed input, needed for SHAP."""
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _ = self.model(x)
        return logits