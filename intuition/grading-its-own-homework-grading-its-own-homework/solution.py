import numpy as np
def honest_score(predictions, answers, trained_on):
    # predictions: what the model guessed for each of this month's customers, 1 = comes back, 0 = doesn't (a numpy array)
    # answers: what each customer really did, 1 = came back, 0 = didn't (a numpy array)
    # trained_on: 1 where the model was trained on that customer (it saw the answer), else 0 (a numpy array)
    # return the model's score: higher is better
    
    # index in trained_on where value = 0
    mask = trained_on == 0
    # same index in predictions and answers
    prediction = predictions[mask]
    # calculate accuracy
    answer = answers[mask]
    # return the final score
    return np.mean( prediction == answer)