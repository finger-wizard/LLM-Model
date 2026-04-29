import os
from tqdm import tqdm

folder_path = r"C:\Users\amiro\Desktop\Python Testing\gpt-course"

input_files = ["input.txt", "articles.txt"]

train_file = "train_split.txt"
val_file = "val_split.txt"
vocab_file = "vocab.txt"

print("Reading files...")

full_text = ""

for filename in tqdm(input_files):
    path = os.path.join(folder_path, filename)
    with open(path, "r", encoding="utf-8") as f:
        full_text += f.read() + "\n"

print("Total characters:", len(full_text))

# OPTIONAL: clean non-English chars (important)
full_text = ''.join([c for c in full_text if ord(c) < 128])

split_idx = int(len(full_text) * 0.9)

train_text = full_text[:split_idx]
val_text = full_text[split_idx:]

with open(train_file, "w", encoding="utf-8") as f:
    f.write(train_text)

with open(val_file, "w", encoding="utf-8") as f:
    f.write(val_text)

print("Train/Val files created")

# vocab
chars = sorted(list(set(full_text)))

with open(vocab_file, "w", encoding="utf-8") as f:
    for c in chars:
        f.write(c)

print("vocab.txt created")