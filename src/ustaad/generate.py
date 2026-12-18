"""Load the language model and use it to answer questions.

The same `Tutor.ask` method is used in every experiment. In E1 and E2 it is
called with a question only, and in E3 and E4 it is also given the textbook
paragraphs found by the retrieval step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config


@dataclass
class Answer:
    """One answer from the model, together with how long it took."""

    text: str
    seconds: float


class Tutor:
    """A thin wrapper around a chat model that answers Biology questions."""

    def __init__(self, model_name: str = config.MODEL_NAME, adapter_path: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:  # newer versions of transformers use `dtype`
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
        except TypeError:  # older versions use `torch_dtype`
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")

        # In E2 and E4 a trained LoRA adapter is loaded on top of the base model.
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def ask(self, question: str, context: str | None = None) -> Answer:
        """Answer one question, optionally using textbook text as context."""
        user_message = question
        if context:
            user_message = config.RAG_TEMPLATE.format(context=context, question=question)

        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        start = time.time()
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=config.DO_SAMPLE,
                repetition_penalty=config.REPETITION_PENALTY,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        seconds = time.time() - start

        # Keep only the newly generated tokens, not the prompt.
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return Answer(text=text, seconds=seconds)
