# === Q2 SELF-REFLECTION (0.5 point) ===
# Write at least 25 words below. Aim for 3-5 sentences.
# Say whether you used GenAI, artificial intelligence,
# machine learning, or a coding assistant for this question.
# If yes, name the tool and summarize or copy the prompt(s).
# If no, explain why not.
# Say how you checked your answer.
# Include at least one concrete project detail, such as a function name,
# file name, map name, test id, or command you ran.
#
# YOUR RESPONSE:
# I did not use GenAI, artificial intelligence, a machine learning model, or a coding assistant for this question because it is not allowed. 
# I checked my answer by running the autograder test and looking through scenario_answers.py. 
# I know this answer makes sense because we would want to reduce noise over discount because noise could cause the robot to make suboptimal decisions, so lowering this value helps the robot make more reliable choices.
# === END Q2 SELF-REFLECTION ===

def causeway_settings():
    # Return (discount, noise). Change only one from the defaults (0.9, 0.2).
    discount = 0.9
    noise = 0.0
    return (discount, noise)


# === Q3 SELF-REFLECTION (0.5 point) ===
# Write at least 25 words below. Aim for 3-5 sentences.
# Say whether you used GenAI, artificial intelligence,
# machine learning, or a coding assistant for this question.
# If yes, name the tool and summarize or copy the prompt(s).
# If no, explain why not.
# Say how you checked your answer.
# Include at least one concrete project detail, such as a function name,
# file name, map name, test id, or command you ran.
#
# YOUR RESPONSE:
#
# === END Q3 SELF-REFLECTION ===

def near_risky_settings():
    return 'NOT POSSIBLE'

def near_cautious_settings():
    return (0.3, 0.2, 0.0)

def base_risky_settings():
    return (0.9, 0.0, 0.0)

def base_cautious_settings():
    return (0.9, 0.2, 0.0)

def avoid_outcomes_settings():
    return (0.9, 0.0, 1.0)


# === Q8 SELF-REFLECTION (0.5 point) ===
# Write at least 25 words below. Aim for 3-5 sentences.
# Say whether you used GenAI, artificial intelligence,
# machine learning, or a coding assistant for this question.
# If yes, name the tool and summarize or copy the prompt(s).
# If no, explain why not.
# Say how you checked your answer.
# Include at least one concrete project detail, such as a function name,
# file name, map name, test id, or command you ran.
#
# YOUR RESPONSE:
# I did not use any GenAI, artificial intelligence, machine learning, or coding assistant for this question because it is not allowed for this assignment.
# I checked my answer by running the autograder.py command in the terminal and ensuring that my values for the learning_settings() function made sense.
# === END Q8 SELF-REFLECTION ===

def learning_settings():
    # Return (epsilon, alpha, discount) for reliable windy-training learning.
    epsilon = 0.3 #exploration rate
    alpha = 0.5 #learning rate
    discount = 0.9 #will focus more on long term rewards because closer to 1

    return (epsilon, alpha, discount)


# === Q12 SELF-REFLECTION (0.5 point) ===
# Write at least 25 words below. Aim for 3-5 sentences.
# Say whether you used GenAI, artificial intelligence,
# machine learning, or a coding assistant for this question.
# If yes, name the tool and summarize or copy the prompt(s).
# If no, explain why not.
# Say how you checked your answer.
# Include at least one concrete project detail, such as a function name,
# file name, map name, test id, or command you ran.
#
# YOUR RESPONSE:
#
# === END Q12 SELF-REFLECTION ===

def stale_map_summary():
    # Return a dictionary with keys:
    # "stale_route", "learned_route", "better_policy", and "why".
    return None

for f in [near_risky_settings, near_cautious_settings,
          base_risky_settings, base_cautious_settings,
          avoid_outcomes_settings]:
    r = f()
    print(f.__name__, type(r).__name__, r)