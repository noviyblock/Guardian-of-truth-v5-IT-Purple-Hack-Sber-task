import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .config import CONFIG

def load_model():
    """Загружает модель GigaChat и токенизатор."""
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['hf_model_id'], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['hf_model_id'],
        device_map='auto',
        torch_dtype=CONFIG['torch_dtype'],
        trust_remote_code=True
    )
    model.eval()
    return model, tokenizer

def generate_answer(model, tokenizer, prompt, max_new_tokens=64, temperature=0.0):
    text = f"Вопрос: {prompt}\nОтвет:"
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        try:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=temperature,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
            answer = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            return answer.strip()
        except Exception as e:
            print(f"Generation error: {e}")
            return ""