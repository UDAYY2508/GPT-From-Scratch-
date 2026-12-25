import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionHead(nn.Module):
    def __init__(self, embedding_dim, head_size, block_size):
        super().__init__()

        self.key = nn.Linear(embedding_dim, head_size)
        self.query = nn.Linear(embedding_dim, head_size)
        self.value = nn.Linear(embedding_dim, head_size)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape

        K = self.key(x)
        Q = self.query(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (K.shape[-1] ** 0.5)

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = torch.softmax(scores, dim=-1)

        output = weights @ V

        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            SelfAttentionHead(embedding_dim, head_size, block_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]

        combined_output = torch.cat(head_outputs, dim=-1)

        output = self.projection(combined_output)

        return output

class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            block_size
        )

        self.feed_forward = FeedForward(embedding_dim)

        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        x = x + self.attention(self.layer_norm1(x))

        x = x + self.feed_forward(self.layer_norm2(x))

        return x

class GPTLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        block_size,
        num_heads,
        num_layers
    ):
        super().__init__()

        self.block_size = block_size

        # Character embeddings
        self.token_embedding_table = nn.Embedding(
            vocab_size, embedding_dim
        )

        # Positional embeddings
        self.position_embedding_table = nn.Embedding(
            block_size, embedding_dim
        )

        # Stack of Transformer blocks
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embedding_dim,
                num_heads,
                block_size
            )
            for _ in range(num_layers)
        ])

        # Final normalization
        self.final_norm = nn.LayerNorm(embedding_dim)

        # Convert embeddings into vocabulary predictions
        self.language_head = nn.Linear(
            embedding_dim, vocab_size
        )

    def forward(self, idx):
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(T, device=idx.device)

        position_embeddings = self.position_embedding_table(positions)

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -self.block_size:]

            logits = self(idx_cond)

            logits = logits[:, -1, :]

            probs = torch.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx