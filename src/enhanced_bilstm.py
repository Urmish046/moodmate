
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
        freeze_embeddings=False
    ):
        super().__init__()

        self.pad_idx = pad_idx

        # 1. GloVe pretrained embeddings
        self.embedding = nn.Embedding(
            vocab_size,
            emb_dim,
            padding_idx=pad_idx
        )

        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(
                torch.as_tensor(
                    pretrained_embeddings,
                    dtype=torch.float32
                )
            )

        self.embedding.weight.requires_grad = not freeze_embeddings

        self.emb_dropout = nn.Dropout(0.2)

        # 2. Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden,
            batch_first=True,
            bidirectional=True
        )

        dim = hidden * 2

        # 3. Multi-Head Self Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(dim)

        # 4. Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

        self.norm2 = nn.LayerNorm(dim)

        # 5. Attention Pooling
        self.attention_pool = nn.Linear(dim, 1)

        self.dropout = nn.Dropout(dropout)

        # 6. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_attn=False):

        mask = x != self.pad_idx

        lengths = mask.sum(dim=1).clamp(min=1).cpu()

        # GloVe embeddings
        emb = self.embedding(x)
        emb = self.emb_dropout(emb)

        # BiLSTM
        packed = pack_padded_sequence(
            emb,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, _ = self.lstm(packed)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1)
        )

        # Multi-head attention
        attended, _ = self.attention(
            out,
            out,
            out,
            key_padding_mask=~mask,
            need_weights=False
        )

        out = self.norm1(out + attended)

        # Feed-forward residual connection
        out = self.norm2(out + self.ffn(out))

        # Attention pooling
        scores = self.attention_pool(out).squeeze(-1)

        scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            out * weights.unsqueeze(-1),
            dim=1
        )

        # Prediction
        logits = self.classifier(
            self.dropout(context)
        )

        if return_attn:
            return logits, weights

        return logits
