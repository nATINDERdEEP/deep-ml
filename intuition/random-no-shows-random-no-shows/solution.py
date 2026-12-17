def drop(activations, kept, keep_chance):
    return [a * k / keep_chance for a, k in zip(activations, kept)]