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
# I did not use GenAI, artificial intelligence, a machine learning model, or a coding assistant for this question because it is not allowed. I checked my answer by running the autograder test and looking through scenario_answers.py. I know this answer makes sense because we would want to reduce noise over discount because noise could cause the robot to make suboptimal decisions, so lowering this value helps the robot make more reliable choices.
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
    # Prefer the close survivor station, taking the risky direct route.
    return None


def near_cautious_settings():
    # Prefer the close survivor station, avoiding collapse risk.
    return None


def base_risky_settings():
    # Prefer the distant command base, taking the risky direct route.
    return None


def base_cautious_settings():
    # Prefer the distant command base, avoiding collapse risk.
    return None


def avoid_outcomes_settings():
    # Avoid both positive rescue outcomes and collapse.
    return None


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
#
# === END Q8 SELF-REFLECTION ===

def learning_settings():
    # Return (epsilon, alpha, discount) for reliable windy-training learning.
    return None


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
