import torch
from app.model import GPTLanguageModel

# Load checkpoint from project root
checkpoint = torch.load(
    "minigpt_64d_4layer.pt",
    map_location="cpu",
    weights_only=True
)

# Recover configuration
config = checkpoint["config"]

# Recreate architecture
model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    embedding_dim=config["embedding_dim"],
    block_size=config["block_size"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"]
)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Checkpoint loaded successfully!")

# Test forward pass
dummy_input = torch.randint(
    0,
    config["vocab_size"],
    (2, config["block_size"])
)

with torch.no_grad():
    logits = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", logits.shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))