import re

def check_hallucination(model_answer: str, gold_answer: str) -> bool:
    """Проверяет, является ли ответ галлюцинацией по простым правилам."""
    ma = model_answer.lower().strip()
    ga = gold_answer.lower().strip()
    if not ma:
        return True
    if ga in ma:
        return False
    ga_nums = re.findall(r'\d+', ga)
    if ga_nums:
        ma_nums = re.findall(r'\d+', ma)
        if all(n in ma_nums for n in ga_nums):
            return False
    ga_words = set(ga.split())
    ma_words = set(ma.split())
    if len(ga_words) <= 3 and ga_words.issubset(ma_words):
        return False
    return True

def preprocess(tokenizer, prompt: str, answer: str):
    """Токенизирует промпт и ответ, возвращает token_ids и индекс начала ответа."""
    prompt_text = f"Вопрос: {prompt}\nОтвет:"
    full_text = f"Вопрос: {prompt}\nОтвет: {answer}"

    prompt_tokens = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True)["input_ids"][0]
    full_tokens = tokenizer(full_text, return_tensors="pt", add_special_tokens=True)["input_ids"][0]

    answer_start_idx = len(prompt_tokens)
    token_ids = full_tokens.unsqueeze(0)
    return token_ids, answer_start_idx