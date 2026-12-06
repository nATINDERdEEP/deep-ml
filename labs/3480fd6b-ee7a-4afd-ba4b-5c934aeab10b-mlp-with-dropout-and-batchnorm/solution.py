# --- cell 1 ---
import torch
import torch.nn as nn


class RegularizedMLP(nn.Module):
    """MLP with BatchNorm1d and Dropout for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 dropout_p: float = 0.3):
        super().__init__()

        self.network = nn.Sequential(
            # Hidden block 1
            nn.Linear(input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_p),

            # Hidden block 2
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),

            # Output layer
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (N,)."""
        return self.network(x).squeeze(-1)


def train_model(model, X_train, y_train, epochs=150, lr=1e-2):
    """Train model in-place with BCEWithLogitsLoss + Adam."""

    criterion = nn.BCEWithLogitsLoss()
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()

    for epoch in range(epochs):

        # Clear previous gradients
        optim.zero_grad()

        # Forward pass
        output = model(X_train)

        # Calculate loss
        loss = criterion(output, y_train)

        # Calculate gradients
        loss.backward()

        # Update trainable parameters
        optim.step()

    return model