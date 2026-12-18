"""Shared settings for Ustaad AI.

Keeping these values in one place means every experiment (E1 to E4) uses
exactly the same model, prompt and generation settings, so the results can
be compared fairly.
"""

# The small instruction-tuned language model used in every experiment.
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# The system prompt tells the model what role to play and which language to answer in.
SYSTEM_PROMPT = (
    "You are a helpful 9th class Biology teacher in Pakistan. "
    "Answer clearly and simply. Always answer in the same language as the question: "
    "English for English, Urdu script for Urdu, Roman Urdu for Roman Urdu."
)

# This template is used when textbook paragraphs are added to the question (RAG, in E3 and E4).
RAG_TEMPLATE = (
    "Use this textbook text to answer.\n\n"
    "{context}\n\n"
    "Question: {question}"
)

# Generation settings. do_sample=False makes the answers repeatable, which is
# important when comparing experiments.
MAX_NEW_TOKENS = 300
DO_SAMPLE = False
REPETITION_PENALTY = 1.1
