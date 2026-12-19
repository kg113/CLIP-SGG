'''
    Module contains final Model and all pieces of it.
'''
import inspect
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, GPT2LMHeadModel, GPT2Tokenizer


def _reorder_cache(cache, indices: torch.Tensor):
    """Reorder KV cache along the batch dimension for both DynamicCache and tuple caches."""
    if hasattr(cache, 'batch_select_indices'):
        cache.batch_select_indices(indices)
        return cache
    if hasattr(cache, 'reorder_cache'):
        res = cache.reorder_cache(indices)
        return cache if res is None else res
    return tuple(tuple(t.index_select(0, indices) for t in layer) for layer in cache)

def sanitize_caption(text, escape_latex=False):
    '''
        Cleans and sanitizes caption text:
        1. Removes duplicate periods and spacing artifacts
        2. Optionally escapes special LaTeX/matplotlib characters
        3. Ensures clean sentence ending
    '''
    if not isinstance(text, str):
        text = str(text)
    
    # Step 1: Fix period artifacts before escaping
    import re
    text = re.sub(r'\.\s*\.', '.', text)   # ". ." or ".." → "."
    text = re.sub(r'(\.\s*){2,}', '.', text) # "..." → "."
    text = text.strip()
    
    # Step 2: Escape special LaTeX/matplotlib characters only when rendering in matplotlib
    if escape_latex:
        special_chars = {
            '$': r'\$',
            '_': r'\_',
            '^': r'\^',
            '{': r'\{',
            '}': r'\}',
            '%': r'\%',
            '&': r'\&',
            '#': r'\#',
        }
        for char, escaped in special_chars.items():
            text = text.replace(char, escaped)
    
    # Step 3: Clean trailing punctuation
    while text.endswith('..'):
        text = text[:-1].strip()
    
    return text

class ImageEncoder(nn.Module):
    '''
        Encodes image and returns it's embedding.
    '''

    def __init__(self, model, device='cpu'):
        super(ImageEncoder, self).__init__()
        
        self.device = device

        self.preprocessor = CLIPProcessor.from_pretrained(model)
        self.model = CLIPModel.from_pretrained(model).vision_model.to(self.device)

    def forward(self, image):
        # Supports either a single PIL.Image or a batch list[PIL.Image]
        image = self.preprocessor(images=image, return_tensors='pt').to(self.device)
        image_features = self.model(**image)
        
        # Use pooler_output (global pooling) - compatible with existing dataset
        return image_features.pooler_output

class Mapping(nn.Module):
    '''
        Maps image embedding to GPT-2 embedding.
    '''
    
    def __init__(
        self, 
        ep_len,
        num_layers,
        embed_size, 
        n_heads, 
        forward_expansion, 
        dropout, 
        device='cpu'
    ):
        super(Mapping, self).__init__()
        
        self.ep_len = ep_len
        self.embed_size = embed_size

        self.device = device

        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_size, 
                nhead=n_heads, 
                dim_feedforward=embed_size*forward_expansion, 
                dropout=dropout, 
                batch_first=True, 
                device=device
            ),
            num_layers=num_layers
        ).to(self.device)

        self.mapper = nn.Linear(embed_size, ep_len * embed_size).to(self.device)

        self.init_weights()

    def forward(self, img_embedded, train_mode=False):
        if img_embedded.ndim == 1:  # [1024]
            img_embedded = img_embedded.unsqueeze(0)  # [1, 1024]

        # Treat each global embedding as length-1 sequence so batched items never cross-attend
        x = self.transformer_encoder(img_embedded.unsqueeze(1)).squeeze(1)
        x = self.mapper(x)

        if train_mode or x.shape[0] > 1:
            x = x.view(-1, self.ep_len, self.embed_size)
        else:
            x = x.view(self.ep_len, self.embed_size)

        return x

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

class TextDecoder(nn.Module):
    '''
        Processes embedding into caption.
    '''

    def __init__(self, model, device='cpu'):
        super(TextDecoder, self).__init__()
        
        self.device = device
        
        self.tokenizer = GPT2Tokenizer.from_pretrained(model)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.bos_token_id is None:
            self.tokenizer.bos_token_id = self.tokenizer.eos_token_id

        self.model = GPT2LMHeadModel.from_pretrained(model).to(self.device)
        self.vocab_size = self.model.config.vocab_size
        self._cache_kw = 'cache' if 'cache' in inspect.signature(self.model.forward).parameters else 'past_key_values'

    def forward(self, embedding, attention_mask=None):
        text_features = self.model(inputs_embeds=embedding, attention_mask=attention_mask)
        
        return text_features.logits

    def forward_with_cache(self, embedding, cache=None):
        kwargs = {'inputs_embeds': embedding, 'use_cache': True}
        if cache is not None:
            kwargs[self._cache_kw] = cache
        out = self.model(**kwargs)
        next_cache = out.cache if hasattr(out, 'cache') else out.past_key_values
        return out.logits, next_cache

class Net(nn.Module):
    '''
        Final Model class. Puts all pieces together and generates caption based on image.
    '''
    
    def __init__(self, clip_model, text_model, ep_len, num_layers, n_heads, forward_expansion, dropout, max_len, device='cpu'):
        super(Net, self).__init__()

        self.device = device
        self.ep_len = ep_len

        self.ie = ImageEncoder(model=clip_model, device=device)
        self.mp = Mapping(ep_len=self.ep_len, num_layers=num_layers, embed_size=self.ie.model.config.hidden_size, n_heads=n_heads, forward_expansion=forward_expansion, dropout=dropout, device=device)
        self.td = TextDecoder(model=text_model, device=device)
        
        assert self.ie.model.config.hidden_size == self.td.model.config.n_embd, "Embedding size of models mismatch"

        self.max_len = max_len
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)

        self.freeze_layers()

    def freeze_layers(self):
        for p in [*list(self.ie.parameters()), *list(self.td.parameters())[14:-14]]:
            p.requires_grad = False

    def _decode_tokens(self, token_ids, eos_id):
        if token_ids and token_ids[-1] == eos_id:
            token_ids = token_ids[:-1]
        decoded = self.td.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        decoded = decoded[0].upper() + decoded[1:] if decoded else "No caption generated"
        return sanitize_caption(decoded, escape_latex=False), token_ids

    def generate_from_embeddings(self, img_embedded, temperature=1.0, beam_size=5, repetition_penalty=2.5, min_length=8, length_penalty=0.7):
        '''
            Batched caption generation from precomputed CLIP embeddings using KV-cached Beam Search.
        '''
        if temperature <= 0.0:
            temperature = 1.0
        beam_size = max(1, int(beam_size))

        with torch.inference_mode():
            if img_embedded.ndim == 1:
                img_embedded = img_embedded.unsqueeze(0)
            img_embedded = img_embedded.to(self.device)
            B = img_embedded.shape[0]
            if self.max_len <= 0:
                return [("No caption generated", [])] * B

            img_mapped = self.mp(img_embedded, train_mode=True)  # [B, ep_len, D]

            sos_id = self.td.tokenizer.bos_token_id
            eos_id = self.td.tokenizer.eos_token_id
            V = self.td.vocab_size
            K = beam_size

            sos_emb = self.td.model.transformer.wte(
                torch.tensor([sos_id], device=self.device)
            ).unsqueeze(0).expand(B, 1, -1)
            start_emb = torch.cat([sos_emb, img_mapped], dim=1)  # [B, 1 + ep_len, D]
            prefix_len = start_emb.shape[1]

            start_pos = self.td.model.transformer.wpe(
                torch.arange(prefix_len, device=self.device)
            ).unsqueeze(0)
            start_emb = start_emb + start_pos

            # Step 0: run prefix through GPT-2 once per image and initialize KV cache
            logits, cache = self.td.forward_with_cache(start_emb, cache=None)
            logits = logits[:, -1, :].float() / temperature
            if 0 < min_length:
                logits[:, eos_id] = float('-inf')

            log_probs = torch.log_softmax(logits, dim=-1)
            top_lp, top_tok = torch.topk(log_probs, K, dim=-1)  # [B, K]

            beam_scores = top_lp
            beam_tokens = top_tok.unsqueeze(-1)  # [B, K, 1]
            beam_finished = (top_tok == eos_id)  # [B, K]
            beam_lengths = torch.ones((B, K), device=self.device, dtype=torch.long)

            token_counts = torch.zeros((B * K, V), device=self.device, dtype=torch.int16)
            token_counts.scatter_add_(
                1,
                top_tok.reshape(B * K, 1),
                torch.ones((B * K, 1), device=self.device, dtype=torch.int16),
            )

            if K > 1:
                expand_idx = torch.arange(B, device=self.device).repeat_interleave(K)
                cache = _reorder_cache(cache, expand_idx)

            last_tokens = top_tok.reshape(B * K)
            batch_offsets = (torch.arange(B, device=self.device) * K).unsqueeze(1)  # [B, 1]

            # Steps 1 .. max_len - 1: decode 1 token per step using KV cache across all B*K beams
            for step in range(1, self.max_len):
                if beam_finished.all():
                    break

                tok_emb = self.td.model.transformer.wte(last_tokens).unsqueeze(1)  # [B*K, 1, D]
                pos_emb = self.td.model.transformer.wpe(
                    torch.tensor([prefix_len + step - 1], device=self.device)
                ).unsqueeze(0)
                logits, cache = self.td.forward_with_cache(tok_emb + pos_emb, cache=cache)
                logits = logits[:, -1, :].float() / temperature

                # Vectorized exact exponential repetition penalty (zero CPU-GPU sync)
                if repetition_penalty != 1.0:
                    bt_flat = beam_tokens.reshape(B * K, -1)
                    orig_vals = logits.gather(1, bt_flat)
                    cnts = token_counts.gather(1, bt_flat).float()
                    factors = repetition_penalty ** cnts
                    pen_vals = torch.where(orig_vals > 0, orig_vals / factors, orig_vals * factors)
                    logits.scatter_(1, bt_flat, pen_vals)

                if step < min_length:
                    logits[:, eos_id] = float('-inf')

                log_probs = torch.log_softmax(logits, dim=-1)

                finished_flat = beam_finished.reshape(B * K)
                if finished_flat.any():
                    log_probs[finished_flat] = float('-inf')
                    log_probs[finished_flat, eos_id] = 0.0

                log_probs = log_probs.view(B, K, V)
                cand_raw = beam_scores.unsqueeze(-1) + log_probs  # [B, K, V]
                cand_len = beam_lengths.unsqueeze(-1) + (~beam_finished).long().unsqueeze(-1)
                cand_norm = cand_raw / (cand_len.float() ** length_penalty)

                _, top_idx = torch.topk(cand_norm.view(B, K * V), K, dim=-1)  # [B, K]
                parent_beam = top_idx // V
                next_tok = top_idx % V
                flat_parent = (batch_offsets + parent_beam).reshape(B * K)

                beam_scores = cand_raw.view(B, K * V).gather(1, top_idx)
                was_finished = beam_finished.gather(1, parent_beam)
                beam_lengths = beam_lengths.gather(1, parent_beam) + (~was_finished).long()
                beam_finished = was_finished | (next_tok == eos_id)

                reordered_tokens = beam_tokens.reshape(B * K, -1)[flat_parent].reshape(B, K, -1)
                beam_tokens = torch.cat([reordered_tokens, next_tok.unsqueeze(-1)], dim=-1)

                token_counts = token_counts[flat_parent]
                active_rows = ~was_finished.reshape(B * K)
                if active_rows.any():
                    active_toks = next_tok.reshape(B * K)[active_rows]
                    row_idx = torch.nonzero(active_rows, as_tuple=False).squeeze(1)
                    token_counts[row_idx, active_toks] += 1

                if K > 1:
                    cache = _reorder_cache(cache, flat_parent)

                last_tokens = next_tok.reshape(B * K)

            # Move final winning tokens once to CPU
            winning_tokens = beam_tokens[:, 0, :].cpu().tolist()
            winning_lengths = beam_lengths[:, 0].cpu().tolist()

            results = []
            for b in range(B):
                toks = winning_tokens[b][:winning_lengths[b]]
                results.append(self._decode_tokens(toks, eos_id))
            return results

    def generate_batch(self, imgs, temperature=1.0, beam_size=5, repetition_penalty=2.5, min_length=8, length_penalty=0.7):
        '''
            Batched caption generation from PIL images using KV-cached Beam Search.
        '''
        with torch.inference_mode():
            img_embedded = self.ie(imgs)
            return self.generate_from_embeddings(
                img_embedded,
                temperature=temperature,
                beam_size=beam_size,
                repetition_penalty=repetition_penalty,
                min_length=min_length,
                length_penalty=length_penalty,
            )

    def forward(self, img, temperature=1.0, beam_size=5, repetition_penalty=2.5, min_length=8, length_penalty=0.7):
        '''
            Caption generation for a single image using KV-cached Beam Search.
        '''
        return self.generate_batch(
            [img],
            temperature=temperature,
            beam_size=beam_size,
            repetition_penalty=repetition_penalty,
            min_length=min_length,
            length_penalty=length_penalty,
        )[0]

    def train_forward(self, img_emb, trg_cap, att_mask):
        # trg_cap: [BOS, tok_0, ..., EOS, PAD...]
        sos_ids = trg_cap[:, :1]
        text_ids = trg_cap[:, 1:-1]
        text_mask = att_mask[:, 1:-1]

        y = trg_cap[:, 1:].clone()
        # Ignore padding tokens (att_mask == 0) while preserving the single trailing EOS token (att_mask == 1)
        y[att_mask[:, 1:] == 0] = -100

        img_mapped = self.mp(img_emb, train_mode=True)
        sos_emb = self.td.model.transformer.wte(sos_ids)
        text_emb = self.td.model.transformer.wte(text_ids)

        # Match inference prefix order: [sos_emb, img_mapped, text_emb]
        x = torch.concat([sos_emb, img_mapped, text_emb], dim=1)
        prefix_mask = torch.ones(text_mask.shape[0], 1 + self.ep_len, device=self.device)
        x_mask = torch.concat([prefix_mask, text_mask], dim=1)

        pos_emb = self.td.model.transformer.wpe(torch.arange(x.shape[1], device=self.td.device))
        pos_emb = pos_emb.expand_as(x)

        x += pos_emb

        res = self.td(x, attention_mask=x_mask)

        loss = self.criterion(
            res[:, self.ep_len:, :].reshape(-1, res.shape[-1]), 
            y.reshape(-1)
        )
        
        return loss

if __name__ == '__main__':
    for clip, text in [['openai/clip-vit-base-patch32', 'gpt2']]:
        m = Net(
            clip_model=clip,
            text_model=text,
            ep_len=3,
            num_layers=6,
            n_heads=16, 
            forward_expansion=4, 
            dropout=0.1, 
            max_len=20
        )

        m.eval()
        r = m(torch.randn(3, 224, 224))
        print(r)