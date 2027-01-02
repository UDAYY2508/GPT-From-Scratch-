import torch
from pathlib import Path

from app.model import GPTLanguageModel


class MiniGPTInference:

    def __init__(self):

        self.device = "cpu"

        # Locate checkpoint in project root
        project_root = Path(__file__).resolve().parent.parent

        checkpoint_path = project_root / "checkpoints" / "minigpt_64d_4layer.pt"
        # Load saved checkpoint
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        # Restore configuration
        config = checkpoint["config"]

        # Restore vocabulary mappings
        self.stoi = checkpoint["stoi"]
        self.itos = checkpoint["itos"]

        # Reconstruct model
        self.model = GPTLanguageModel(
            vocab_size=config["vocab_size"],
            embedding_dim=config["embedding_dim"],
            block_size=config["block_size"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"]
        ).to(self.device)

        # Restore trained parameters
        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.model.eval()

    def encode(self, text):

        return [self.stoi[char] for char in text]

    def decode(self, token_ids):

        return "".join(self.itos[idx] for idx in token_ids)

    def generate_text(self, prompt, max_new_tokens=200):

        if not prompt:
            raise ValueError("Prompt cannot be empty.")

        input_ids = self.encode(prompt)

        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=self.device
        )

        with torch.no_grad():

            generated_ids = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens
            )

        generated_text = self.decode(
            generated_ids[0].tolist()
        )

        return generated_text