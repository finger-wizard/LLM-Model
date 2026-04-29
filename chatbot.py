import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

block_size = 192
n_embd = 512
n_head = 8
n_layer = 6
dropout = 0.1

from transformers import GPT2TokenizerFast
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

encode = lambda s: tokenizer.encode(s)
decode = lambda l: tokenizer.decode(l)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = self.ln1(x + self.sa(x))
        x = self.ln2(x + self.ffwd(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        vocab_size = tokenizer.vocab_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]

            logits = logits / 0.9

            top_k = 50
            values, indices = torch.topk(logits, top_k)
            probs = torch.softmax(values, dim=-1)

            if idx.size(1) > 20:
                recent = idx[0, -20:]
                for token in recent:
                    mask = (indices[0] == token)
                    probs[0, mask] *= 0.8

            probs = probs / probs.sum(dim=-1, keepdim=True)

            next_token = indices.gather(-1, torch.multinomial(probs, 1))
            idx = torch.cat((idx, next_token), dim=1)

        return idx


model = GPTLanguageModel().to(device)

checkpoint = torch.load("best_model.pt", weights_only=True)
print(checkpoint.get('best_val', 'No val saved'))

model.load_state_dict(checkpoint['model'])
print(sum(p.numel() for p in model.parameters()))

model.eval()
torch.set_grad_enabled(False)

print("BestModel loaded. Ready.")


while True:
    prompt = input("Prompt: ")
    context = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)

    output = model.generate(context, max_new_tokens=200)[0].tolist()
    text = decode(output)

    text = text.replace(" Id ", " I'd ")
    text = text.replace(" dont ", " don't ")
    text = text.replace(" didnt ", " didn't ")
    text = text.replace(" isnt ", " isn't ")
    text = text.replace(" theres ", " there's ")

    print("Completion:\n", text)