import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    score = np.dot(Q, K.T)
    d_k = K.shape[-1]
    scaled_score = score/np.sqrt(d_k)

    max = np.max(scaled_score, axis = 1, keepdims = True)
    scaled_score = scaled_score - max
    exp_score = np.exp(scaled_score)
    row_sum = np.sum(exp_score, axis = 1, keepdims = True)
    output_score = np.round(exp_score/row_sum, 4)

    return output_score.tolist()
