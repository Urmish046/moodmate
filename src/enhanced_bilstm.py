
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class EnhancedBiLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        num_classes=6,
        emb_dim=100,
        hidden=128,
        dropout=0.3,
        pad_idx=0,
        num_heads=4,
        pretrained_embeddings=None,
        freeze_embeddings=False,
        use_attention=True,
        use_residual=True
    ):
        super().__init__()

        self.pad_idx = pad_idx
        self.use_attention = use_attention
        self.use_residual = use_residual

        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )

        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(
                torch.as_tensor(pretrained_embeddings, dtype=torch.float32)
            )

        self.embedding.weight.requires_grad = not freeze_embeddings

        self.emb_dropout = nn.Dropout(0.2)

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden,
            batch_first=True,
            bidirectional=True
        )

        dim = hidden * 2

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

        self.norm2 = nn.LayerNorm(dim)

        self.attention_pool = nn.Linear(dim, 1)

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_attn=False):

        mask = x != self.pad_idx
        lengths = mask.sum(dim=1).clamp(min=1).cpu()

        emb = self.embedding(x)
        emb = self.emb_dropout(emb)

        packed = pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False
        )

        packed_out, _ = self.lstm(packed)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1)
        )

        # Multi-head attention
        if self.use_attention:
            attended, _ = self.attention(
                out, out, out,
                key_padding_mask=~mask,
                need_weights=False
            )

            if self.use_residual:
                out = self.norm1(out + attended)
            else:
                out = self.norm1(attended)
        else:
            out = self.norm1(out)

        # Feed-forward residual
        ffn_out = self.ffn(out)

        if self.use_residual:
            out = self.norm2(out + ffn_out)
        else:
            out = self.norm2(ffn_out)

        # Attention pooling or mean pooling
        if self.use_attention:
            scores = self.attention_pool(out).squeeze(-1)
            scores = scores.masked_fill(~mask, -1e9)
            weights = torch.softmax(scores, dim=1)

            context = torch.sum(
                out * weights.unsqueeze(-1), dim=1
            )
        else:
            weights = None
            context = (out * mask.unsqueeze(-1)).sum(dim=1)
            context = context / mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1)

        logits = self.classifier(
            self.dropout(context)
        )

        if return_attn:
            return logits, weights

        return logits
