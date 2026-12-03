# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.

    Steps:
    1. Create optimizer: Adam(get_parameters(model), lr=lr).
    2. For each epoch:
       a. Shuffle training data (Tensor.randperm or numpy shuffle).
       b. Iterate mini-batches: zero_grad -> forward -> loss -> backward -> step.
       c. Set Tensor.training = False, evaluate on val set.
       d. Append {'epoch', 'train_loss', 'val_loss', 'val_accuracy'} to history.
    3. Return the history list.
    """
    history = []

    opt = Adam(get_parameters(model), lr=lr)

    for epoch in range(epochs):

        Tensor.training = True

        train_loss = 0.0
        train_total = 0

        perm = Tensor.randperm(len(X_train)).realize()

        for i in range(0, len(X_train), batch_size):
            # Extract shuffled batch indices
            indices = perm[i:i + batch_size]
            X_batch = X_train[indices]
            y_batch = y_train[indices]

            opt.zero_grad()
            logits = model(X_batch)
            loss = logits.sparse_categorical_crossentropy(y_batch)
            loss.backward()
            opt.step()

            train_loss += loss.item() * len(X_batch)
            train_total += len(X_batch)

      
        avg_train_loss = train_loss / train_total

        Tensor.training = False

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        for i in range(0, len(X_val), batch_size):
            X_batch_val = X_val[i:i + batch_size]
            y_batch_val = y_val[i:i + batch_size]
            logits = model(X_batch_val)

            loss = logits.sparse_categorical_crossentropy(y_batch_val)
            predictions = logits.argmax(axis=-1)
            val_loss += loss.item() * len(X_batch_val)

            val_correct += (predictions == y_batch_val).sum().item()
            val_total += len(X_batch_val)
            
            
        avg_val_loss = val_loss / val_total
        val_accuracy = val_correct / val_total
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy
        })

    return history