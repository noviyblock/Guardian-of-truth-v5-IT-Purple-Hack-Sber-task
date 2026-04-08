"""
features.py — Feature extraction для Guardian of Truth v2

Содержит:
- preprocess() — токенизация prompt + answer
- FeatureAccumulatorV2 — снятие фичей с forward pass GigaChat
"""
import numpy as np
import torch


def preprocess(tokenizer, prompt: str, answer: str):
    """
    Токенизация prompt + answer через chat template.
    Возвращает: (token_ids [1, seq_len], answer_start_idx)
    """
    # Кодируем только промпт — чтобы узнать длину
    messages_prompt = [{"role": "user", "content": prompt}]
    prompt_enc = tokenizer.apply_chat_template(
        messages_prompt,
        add_generation_prompt=True,
        tokenize=True,
    )
    if isinstance(prompt_enc, dict):
        prompt_token_ids = prompt_enc["input_ids"]
    else:
        prompt_token_ids = prompt_enc
    answer_start_idx = len(prompt_token_ids)

    # Кодируем полную последовательность prompt + answer
    messages_full = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    full_enc = tokenizer.apply_chat_template(
        messages_full,
        tokenize=True,
    )
    if isinstance(full_enc, dict):
        token_ids = full_enc["input_ids"]
    else:
        token_ids = full_enc

    token_ids = torch.tensor([token_ids], dtype=torch.long)
    return token_ids, answer_start_idx


# Тест
test_ids, test_start = preprocess(tokenizer, "Тестовый вопрос?", "Тестовый ответ.")
print(f"Test: seq_len={test_ids.shape[1]}, answer_start={test_start}")
del test_ids

class FeatureAccumulatorV2:
    """Расширенный сборщик фичей с хуками на скрытые состояния."""

    def __init__(self, model, probe_layers: list[int]):
        self.model = model
        self.probe_layers = probe_layers
        self._hooks = []
        self._hidden = {}

    # --- Context manager для хуков ---
    def attach(self):
        self._hidden.clear()
        for idx in self.probe_layers:
            name = f"layer_{idx}"
            def _make(n):
                def _fn(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self._hidden[n] = h.detach()
                return _fn
            self._hooks.append(
                self.model.model.layers[idx].register_forward_hook(_make(name))
            )

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *_):
        self.detach()

    # --- Основной метод: вычисление всех фичей ---
    def compute_features(self, logits, input_ids, answer_start, tokenizer=None):
        """
        Args:
            logits:       [1, seq_len, vocab]
            input_ids:    [1, seq_len]
            answer_start: индекс начала ответа
            tokenizer:    для детекции числовых токенов
        Returns:
            dict с numpy arrays
        """
        seq_len = input_ids.shape[1]
        n_answer = seq_len - answer_start
        if n_answer <= 0:
            return None

        # ==============================
        # A. UNCERTAINTY FEATURES (30)
        # ==============================
        uncertainty_arr = self._compute_uncertainty(
            logits, input_ids, answer_start, seq_len, n_answer, tokenizer
        )

        # ==============================
        # B. INTERNAL FEATURES (~170)
        # ==============================
        internal_arr = self._compute_internal(
            input_ids, answer_start, seq_len, n_answer
        )

        # ==============================
        # C. PROBE VECTORS (3 штуки)
        # ==============================
        probe_prompt_last, probe_answer_mean, probe_mid_mean = \
            self._compute_probes(answer_start, seq_len)

        self._hidden.clear()

        return {
            "uncertainty": uncertainty_arr,
            "internal_scalars": internal_arr,
            "probe_prompt_last": probe_prompt_last,
            "probe_answer_mean": probe_answer_mean,
            "probe_mid_mean": probe_mid_mean,
        }

    # --- A. Uncertainty ---
    def _compute_uncertainty(self, logits, input_ids, answer_start, seq_len, n_answer, tokenizer):
        answer_logits = logits[0, answer_start - 1 : seq_len - 1, :].float()
        answer_ids = input_ids[0, answer_start : seq_len]

        log_probs = torch.log_softmax(answer_logits, dim=-1)
        token_lp = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(-1)

        probs = torch.softmax(answer_logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        top1 = probs.max(dim=-1).values
        top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).values.sum(dim=-1)
        top10 = probs.topk(min(10, probs.shape[-1]), dim=-1).values.sum(dim=-1)

        feats = []

        # --- Базовые (19 штук) ---
        feats.append(token_lp.mean().item())
        feats.append(token_lp.min().item())
        feats.append(token_lp.max().item())
        feats.append(token_lp.std().item() if n_answer > 1 else 0.0)
        feats.append(token_lp.median().item())
        feats.append(entropy.mean().item())
        feats.append(entropy.max().item())
        feats.append(entropy.min().item())
        feats.append(entropy.std().item() if n_answer > 1 else 0.0)
        feats.append(entropy.median().item())
        feats.append(torch.exp(-token_lp.mean()).item())       # perplexity
        feats.append(float(n_answer))                           # длина ответа
        feats.append(token_lp[0].item())                        # первый токен
        feats.append(token_lp[-1].item() if n_answer > 0 else 0.0)  # последний
        feats.append(top1.mean().item())
        feats.append(top1.min().item())
        feats.append(top5.mean().item())
        feats.append(top5.min().item())
        feats.append(top10.mean().item())

        # --- Позиционные паттерны (6 штук) ---
        if n_answer >= 4:
            positions = torch.arange(n_answer, dtype=torch.float32)
            pos_mean = positions.mean()
            lp_cpu = token_lp.cpu().float()
            lp_mean = lp_cpu.mean()
            ent_cpu = entropy.cpu().float()
            ent_mean = ent_cpu.mean()

            # Slope log-prob
            denom = ((positions - pos_mean) ** 2).sum().clamp(min=1e-10)
            slope_lp = ((positions - pos_mean) * (lp_cpu - lp_mean)).sum() / denom
            feats.append(slope_lp.item())

            # Slope entropy
            slope_ent = ((positions - pos_mean) * (ent_cpu - ent_mean)).sum() / denom
            feats.append(slope_ent.item())

            # Первая vs вторая половина
            half = n_answer // 2
            feats.append(token_lp[:half].mean().item() - token_lp[half:].mean().item())
            feats.append(entropy[:half].mean().item() - entropy[half:].mean().item())

            # Скользящее окно variance
            win = 4
            if n_answer >= win:
                lp_unf = lp_cpu.unfold(0, win, 1)
                wvars = lp_unf.var(dim=-1)
                feats.append(wvars.mean().item())
                feats.append(wvars.max().item())
            else:
                feats.extend([0.0, 0.0])
        else:
            feats.extend([0.0] * 6)

        # --- Числовые токены (5 штук) ---
        if tokenizer is not None:
            num_mask = []
            for tid in answer_ids.cpu().tolist():
                tok_str = tokenizer.decode([tid])
                num_mask.append(any(c.isdigit() for c in tok_str))
            num_mask_t = torch.tensor(num_mask, dtype=torch.bool)
            if num_mask_t.any():
                num_lp = token_lp.cpu()[num_mask_t]
                num_ent = entropy.cpu()[num_mask_t]
                feats.append(num_lp.mean().item())
                feats.append(num_lp.min().item())
                feats.append(num_ent.mean().item())
                feats.append(float(num_mask_t.sum().item()))
                feats.append(float(num_mask_t.sum().item()) / n_answer)
            else:
                feats.extend([0.0] * 5)
        else:
            feats.extend([0.0] * 5)

        return np.array(feats, dtype=np.float32)

    # --- B. Internal ---
    def _compute_internal(self, input_ids, answer_start, seq_len, n_answer):
        answer_ids = input_ids[0, answer_start:seq_len]
        layer_keys = [f"layer_{i}" for i in self.probe_layers]
        feats = []

        # --- Per-layer (8 метрик × 14 слоёв = 112) ---
        for idx, key in zip(self.probe_layers, layer_keys):
            hs = self._hidden[key][0]  # [seq_len, hidden_dim]

            # 1. Норма в answer_start-1
            feats.append(hs[answer_start - 1].norm().item())

            # 2-5. Нормы по всем позициям ответа
            ans_hs = hs[answer_start:seq_len]
            norms = ans_hs.norm(dim=-1)
            feats.append(norms.mean().item())
            feats.append(norms.std().item() if n_answer > 1 else 0.0)
            feats.append(norms.min().item())
            feats.append(norms.max().item())

            # 6-7. Logit lens entropy
            with torch.no_grad():
                normed = self.model.model.norm(ans_hs.unsqueeze(0))
                ll = self.model.lm_head(normed).float()
            ll_probs = torch.softmax(ll[0], dim=-1)
            ll_ent = -(ll_probs * torch.log(ll_probs + 1e-10)).sum(dim=-1)
            feats.append(ll_ent.mean().item())
            feats.append(ll_ent.std().item() if n_answer > 1 else 0.0)

            # 8. Logit lens accuracy
            ll_preds = ll[0].argmax(dim=-1)
            ll_acc = (ll_preds == answer_ids.to(ll_preds.device)).float().mean().item()
            feats.append(ll_acc)

        # --- Layer disagreement (cosine sim, 13 пар × 2 = 26) ---
        for i in range(len(layer_keys) - 1):
            hs_a = self._hidden[layer_keys[i]][0][answer_start:seq_len]
            hs_b = self._hidden[layer_keys[i + 1]][0][answer_start:seq_len]
            cos_sim = torch.nn.functional.cosine_similarity(hs_a, hs_b, dim=-1)
            feats.append(cos_sim.mean().item())
            feats.append(cos_sim.std().item() if n_answer > 1 else 0.0)

        # --- KL-divergence между слоями (3 пары × 2 = 6) ---
        kl_pairs = [
            (0, len(self.probe_layers) - 1),                      # первый↔последний
            (0, len(self.probe_layers) // 2),                      # первый↔средний
            (len(self.probe_layers) // 2, len(self.probe_layers) - 1),  # средний↔последний
        ]
        for (ia, ib) in kl_pairs:
            hs_a = self._hidden[layer_keys[ia]][0][answer_start:seq_len].unsqueeze(0)
            hs_b = self._hidden[layer_keys[ib]][0][answer_start:seq_len].unsqueeze(0)
            with torch.no_grad():
                ll_a = self.model.lm_head(self.model.model.norm(hs_a)).float()
                ll_b = self.model.lm_head(self.model.model.norm(hs_b)).float()
            p_a = torch.softmax(ll_a[0], dim=-1)
            p_b = torch.softmax(ll_b[0], dim=-1)
            kl = (p_b * (torch.log(p_b + 1e-10) - torch.log(p_a + 1e-10))).sum(dim=-1)
            feats.append(kl.mean().item())
            feats.append(kl.max().item())

        # --- Глобальные метрики (5 штук) ---
        PER_LAYER = 8
        ll_entropies = [feats[i * PER_LAYER + 5] for i in range(len(self.probe_layers))]
        ll_accs = [feats[i * PER_LAYER + 7] for i in range(len(self.probe_layers))]

        # Entropy drop & ratio
        feats.append(ll_entropies[0] - ll_entropies[-1])
        feats.append(ll_entropies[-1] / (ll_entropies[0] + 1e-10))

        # Monotonicity: доля пар где entropy уменьшается
        decreases = sum(1 for i in range(len(ll_entropies) - 1)
                       if ll_entropies[i + 1] < ll_entropies[i])
        feats.append(decreases / max(len(ll_entropies) - 1, 1))

        # Accuracy improvement & final
        feats.append(ll_accs[-1] - ll_accs[0])
        feats.append(ll_accs[-1])

        return np.array(feats, dtype=np.float32)

    # --- C. Probe vectors ---
    def _compute_probes(self, answer_start, seq_len):
        layer_keys = [f"layer_{i}" for i in self.probe_layers]

        # Probe 1: последний слой, позиция answer_start-1
        last_hs = self._hidden[layer_keys[-1]][0]
        probe_prompt_last = last_hs[answer_start - 1].cpu().float().numpy()

        # Probe 2: последний слой, mean по ответу
        probe_answer_mean = last_hs[answer_start:seq_len].mean(dim=0).cpu().float().numpy()

        # Probe 3: средний слой, mean по ответу
        mid_key = layer_keys[len(self.probe_layers) // 2]
        mid_hs = self._hidden[mid_key][0]
        probe_mid_mean = mid_hs[answer_start:seq_len].mean(dim=0).cpu().float().numpy()

        return probe_prompt_last, probe_answer_mean, probe_mid_mean


print(f"FeatureAccumulatorV2 ready, {len(CONFIG['probe_layers'])} probe layers")
