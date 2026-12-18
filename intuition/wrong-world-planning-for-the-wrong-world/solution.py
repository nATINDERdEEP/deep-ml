import numpy as np

def wasted(true_chances, planned_chances):
    p = np.array(true_chances, dtype=float)
    q = np.array(planned_chances, dtype=float)

    entropy = -np.sum(p * np.log2(p))
    cross_entropy = -np.sum(p * np.log2(q))

    return float(cross_entropy - entropy)