import math
def chance_shared(people, days):
    # people: how many people are in the room
    # days: how many equally likely birthdays there are (365 on Earth)
    # return the chance, from 0 to 1, that at least two of them share a birthday
    # prob_same = 1 - prob_differnet_days
    prob_different_days = math.perm(days, people)/(days**people)
    return 1 - prob_different_days
    
