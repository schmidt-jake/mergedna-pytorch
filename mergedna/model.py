"""The full MergeDNA model: local encoder -> latent encoder -> latent decoder -> local decoder."""

import torch


class LocalEncoder(torch.nn.Module):
    def __init__(self, embed: torch.nn.Embedding, window_size: int, encoder: torch.nn.Module):
        super().__init__()
        self.embed = embed
        self.window_size = window_size
        self.encoder = encoder

    def forward(
        self,
        x: torch.Tensor,  # (B, S)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(x)  # (B, S, D)
        x = x.unflatten(-2, (self.window_size, -1))  # (B, W, S//W, D)
        x, source_matrix = self.encoder(x)
        return x, source_matrix


class MergeDNA(torch.nn.Module):
    def __init__(
        self,
        local_encoder: torch.nn.Module,
        latent_encoder: torch.nn.Module,
        latent_decoder: torch.nn.Module,
        local_decoder: torch.nn.Module,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.latent_encoder = latent_encoder
        self.latent_decoder = latent_decoder
        self.local_decoder = local_decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_features = self.local_encoder(x)
        latent_features = self.latent_encoder(local_features)
        decoded_latent = self.latent_decoder(latent_features)
        return self.local_decoder(decoded_latent)
