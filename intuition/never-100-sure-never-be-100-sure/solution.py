def target(correct, classes, doubt):
    # correct: the right class's number (0 is the first)
    # classes: how many classes there are
    # doubt: 0 to 1, how much of your belief to spread around
    # return the chance to train toward for each class
    output = [0]*classes
    output[correct] = 1-doubt
    output =  [element + doubt/classes for element in output]
    return output
