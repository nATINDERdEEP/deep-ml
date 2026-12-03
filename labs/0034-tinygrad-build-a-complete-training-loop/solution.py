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
    
    optim = Adam(get_parameters(model), lr=lr)
    
    for eph in range(epochs):
        perm = Tensor.randperm(len(X_train)).realize()
        
        train_loss = 0.0
        total_training_examples = 0
        
        with Tensor.train():
            for i in range(0, len(X_train), batch_size):
                indices = perm[i:i+batch_size]
                
                X_batch = X_train[indices]
                y_batch = y_train[indices]
                
                optim.zero_grad()
                logits = model(X_batch)
                loss = logits.sparse_categorical_crossentropy(y_batch)
                loss.backward()
                optim.step()
                
                train_loss += loss.item()*len(X_batch)
                total_training_examples += len(X_batch)
            
            avg_train_loss = train_loss / total_training_examples
        
        Tensor.training = False
        
        val_loss = 0.0
        correct_count = 0
        total_validation_examples = 0
        
        for i in range(0, len(X_val), batch_size):
            X_val_batch = X_val[i:i+batch_size]
            y_val_batch = y_val[i:i+batch_size]
            logits = model(X_val_batch)
            loss = logits.sparse_categorical_crossentropy(y_val_batch)
            predictions = logits.argmax(axis = -1)
            
            val_loss += loss.item()*len(X_val_batch)
            total_validation_examples += len(X_val_batch)
            correct_count += (predictions == y_val_batch ).sum().item()
        
        avg_val_loss = val_loss/total_validation_examples
        val_accuracy = correct_count/total_validation_examples
        history.append({
            'epoch': eph + 1 ,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy
            })

    return history