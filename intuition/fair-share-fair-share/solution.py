import numpy as np
def typical(values):
    # values: a list of numbers
    # return one number that stands for the whole list
    values = np.array(values)

    return values.sum()/len(values)
