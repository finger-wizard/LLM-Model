import torch
import torch.nn as nn
from torch.nn import functional as F
import mmap
import random
import argparse
import os

# ------------------ ARGUMENTS ------------------
parser = argparse.ArgumentParser()
parser.add_argument('-batch_size', type=int, required=True)
args = parser.parse_args()

batch_size = args.batch_size

# ------------------ DEVICE ------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", device)

# ------------------ HYPERPARAMETERS ------------------
block_size = 192
max_iters = 20000
learning_rate = 2e-4
eval_iters = 200
eval_interval = 200
n_embd = 512
n_head = 8
n_layer = 6
dropout = 0.1

# ------------------ TOKENIZER ------------------
from transformers import GPT2TokenizerFast
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

encode = lambda s: tokenizer.encode(s)
decode = lambda l: tokenizer.decode(l)
vocab_size = tokenizer.vocab_size

# ------------------ DATA ------------------
def get_random_chunk(split):
    filename = "output_train.txt" if split == 'train' else "output_val.txt"

    with open(filename, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_size = len(mm)

            while True:
                start_pos = random.randint(0, max(0, file_size - 1000))
                mm.seek(start_pos)

                block = mm.read(1000)
                text = block.decode('utf-8', errors='ignore')

                tokens = encode(text)

                if len(tokens) >= block_size + 1:
                    tokens = tokens[:block_size + 1]
                    return torch.tensor(tokens, dtype=torch.long)

def get_batch(split):
    data = get_random_chunk(split)
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# ------------------ MODEL ------------------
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

        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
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
    def __init__(self, n_embd):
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
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = self.ln1(x + self.sa(x))
        x = self.ln2(x + self.ffwd(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

# ------------------ INIT ------------------
model = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ------------------ RESUME ------------------
if os.path.exists("checkpoint.pt"):
    checkpoint = torch.load("checkpoint.pt", weights_only=True)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    print("Resumed training from checkpoint")
else:
 print("Training from scratch")

# ------------------ LOSS ------------------
@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ------------------ TRAIN LOOP ------------------
best_val = float('inf')

for iter in range(max_iters):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train {losses['train']:.3f}, val {losses['val']:.3f}")

        # SAVE REGULAR CHECKPOINT (resume training)
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict()
        }, "checkpoint.pt")
        print(f"Checkpoint saved at step {iter}")

        # SAVE BEST MODEL (only when improved)
        if losses['val'] < best_val:
            best_val = losses['val']
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict()
            }, "best_model.pt")
            print(" Saved best model")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

# ------------------ FINAL SAVE ------------------
torch.save(model.state_dict(), "model.pt")
print("Final model saved")