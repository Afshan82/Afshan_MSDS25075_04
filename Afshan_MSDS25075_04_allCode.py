import pandas as pd
import torch
from torch.utils.data import Dataset
import re

START_TOKEN = "<afshan_MSDS25075>"
END_TOKEN = "</afshan_MSDS25075>"
SEP_TOKEN = "[SEP]"

def clean_text(text):
    text = str(text)
    text = text.lower()
    # Replace code blocks with [code]
    text = re.sub(r'<code>.*?</code>', ' [code] ', text, flags=re.DOTALL)
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    # Remove unnecessary special characters but keep some basic punctuation
    text = re.sub(r'[^a-z0-9\s\[\]\?\.\,]', ' ', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class QADataset(Dataset):
    def __init__(self, tokenizer, max_samples=5000, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # ðŸ”¹ Load data
        try:
            questions = pd.read_csv("Questions.csv", encoding="latin1", nrows=max_samples * 2)
            answers = pd.read_csv("Answers.csv", encoding="latin1", nrows=max_samples * 2)
            merged = questions.merge(answers, left_on='Id', right_on='ParentId').head(max_samples)
        except Exception as e:
            print(f"Error loading CSV files: {e}")
            merged = pd.DataFrame(columns=['Title', 'Body_x', 'Body_y'])

        # ðŸ”¹ Preprocess inputs and targets
        self.samples = []
        for _, row in merged.iterrows():
            q_text = clean_text(str(row['Title']) + " " + str(row['Body_x']))
            a_text = clean_text(str(row['Body_y']))
            
            # Sequence: <START> Question [SEP] Answer <END>
            full_text = f"{START_TOKEN} {q_text} {SEP_TOKEN} {a_text} {END_TOKEN}"
            self.samples.append(full_text)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.samples[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        
        # In causal language modeling, labels are usually the same as input_ids 
        # (shifting is handled in the loss function or training loop)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone()
        }
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        return torch.matmul(attention, v), attention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.nhead = nhead
        self.d_model = d_model
        self.d_k = d_model // nhead
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention()

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        # Linear projection and split into heads
        q = self.q_linear(q).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        
        # Apply attention
        x, _ = self.attention(q, k, v, mask=mask)
        
        # Concatenate heads and final linear
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.out_linear(x)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=1024, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, d_ff=1024, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, nhead)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Sublayer 1: Attention + Residual + Norm
        attn_out = self.attention(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Sublayer 2: FeedForward + Residual + Norm
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4, d_ff=1024, max_len=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, nhead, d_ff) for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        # x: [batch, seq_len]
        x = self.embedding(x)
        x = self.pos_encoding(x)
        
        for layer in self.layers:
            x = layer(x, mask=mask)
            
        return self.fc_out(x)
import math
from nltk.translate.bleu_score import sentence_bleu

def calculate_perplexity(loss):
    return math.exp(loss)

def calculate_bleu(reference, prediction):
    ref = [reference.split()]
    pred = prediction.split()
    return sentence_bleu(ref, pred)

def calculate_accuracy(preds, labels, pad_id):
    # Flatten everything
    preds = preds.reshape(-1)
    labels = labels.reshape(-1)
    
    mask = labels != pad_id
    if mask.sum() == 0:
        return 0.0
    correct = (preds == labels) & mask
    return correct.sum().item() / mask.sum().item()

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from data_utils import QADataset, START_TOKEN, END_TOKEN, SEP_TOKEN
from model import TransformerModel
import matplotlib.pyplot as plt
import os
import math
from utils_metrics import calculate_perplexity, calculate_accuracy
import tqdm

# ðŸ”¹ Configuration
MODEL_NAME = "openai-community/openai-gpt"
MAX_LENGTH = 128
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("weights", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# ðŸ”¹ Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
special_tokens = {'pad_token': '[PAD]', 'additional_special_tokens': [START_TOKEN, END_TOKEN, SEP_TOKEN]}
tokenizer.add_special_tokens(special_tokens)

# ðŸ”¹ Dataset
dataset = QADataset(tokenizer, max_samples=5000, max_length=MAX_LENGTH)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_data, val_data = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

# ðŸ”¹ Model
model = TransformerModel(vocab_size=len(tokenizer), max_len=MAX_LENGTH).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

def create_causal_mask(size):
    mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
    return ~mask # True means "allow", False means "mask"

best_val_loss = float('inf')
patience = 3
counter = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(EPOCHS):
    model.train()
    total_loss, total_acc = 0, 0
    
    for batch in tqdm.tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
        ids = batch['input_ids'].to(DEVICE)
        # Shift inputs and targets for causal modeling
        # Input: [T1, T2, T3], Target: [T2, T3, T4]
        inputs = ids[:, :-1]
        targets = ids[:, 1:]
        
        mask = create_causal_mask(inputs.size(1)).to(DEVICE)
        
        optimizer.zero_grad()
        output = model(inputs, mask=mask)
        
        loss = criterion(output.reshape(-1, len(tokenizer)), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_acc += calculate_accuracy(torch.argmax(output, dim=-1), targets, tokenizer.pad_token_id)

    # Validation
    model.eval()
    val_loss, val_acc = 0, 0
    with torch.no_grad():
        for batch in tqdm.tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            ids = batch['input_ids'].to(DEVICE)
            inputs = ids[:, :-1]
            targets = ids[:, 1:]
            mask = create_causal_mask(inputs.size(1)).to(DEVICE)
            
            output = model(inputs, mask=mask)
            loss = criterion(output.reshape(-1, len(tokenizer)), targets.reshape(-1))
            
            val_loss += loss.item()
            val_acc += calculate_accuracy(torch.argmax(output, dim=-1), targets, tokenizer.pad_token_id)

    avg_train_loss = total_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    avg_train_acc = total_acc / len(train_loader)
    avg_val_acc = val_acc / len(val_loader)
    
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    train_accs.append(avg_train_acc)
    val_accs.append(avg_val_acc)
    
    print(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f} | PPL: {math.exp(avg_val_loss):.2f}")

    # Checkpointing
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "weights/best_model.pth")
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping...")
            break
            
    scheduler.step()

# ðŸ”¹ Visualization
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.title('Accuracy')
plt.legend()
plt.savefig("graphs/results.png")
print("âœ… Training complete. Graphs saved in graphs/ directory.")
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import TransformerModel
from data_utils import START_TOKEN, END_TOKEN, SEP_TOKEN, clean_text
import math

def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float('Inf')):
    """ Filter a distribution of logits using top-k and/or nucleus (top-p) filtering """
    top_k = min(top_k, logits.size(-1))  # Safety check
    if top_k > 0:
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = filter_value
    return logits

def generate_answer(model, tokenizer, question, max_len=64, device='cpu', top_k=50, top_p=0.9, temp=1.0):
    model.eval()
    q_clean = clean_text(question)
    input_str = f"{START_TOKEN} {q_clean} {SEP_TOKEN}"
    input_ids = tokenizer.encode(input_str, return_tensors='pt').to(device)

    with torch.no_grad():
        for _ in range(max_len):
            # Causal mask for the current sequence
            mask = torch.ones((1, input_ids.size(1), input_ids.size(1))).to(device)
            # Actually our model forward handles the mask if we pass it
            # But since it's autoregressive, we just need the last logit
            
            # Note: For efficiency in generation, we usually use KV caching, 
            # but for this small model, we'll just re-run the sequence.
            logits = model(input_ids)[0, -1, :] / temp
            
            # Filter and Sample
            filtered_logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            if next_token.item() == tokenizer.convert_tokens_to_ids(END_TOKEN):
                break
                
    full_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    # Extract only the answer part after the SEP_TOKEN
    if SEP_TOKEN in full_text:
        answer = full_text.split(SEP_TOKEN)[-1].strip()
    else:
        answer = full_text
    return answer

if __name__ == "__main__":
    MODEL_NAME = "openai-community/openai-gpt"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    special_tokens = {'pad_token': '[PAD]', 'additional_special_tokens': [START_TOKEN, END_TOKEN, SEP_TOKEN]}
    tokenizer.add_special_tokens(special_tokens)

    model = TransformerModel(vocab_size=len(tokenizer)).to(DEVICE)
    try:
        model.load_state_dict(torch.load("weights/best_model.pth", map_location=DEVICE))
        print("[OK] Model weights loaded.")
    except:
        print("[WARNING] Could not load weights. Running with random initialization.")

    print("\n--- Programming QA Assistant (Interactive) ---")
    print("Type 'exit' to quit.")
    
    while True:
        user_input = input("\nAsk a Python question: ")
        if user_input.lower() == 'exit':
            break
            
        answer = generate_answer(model, tokenizer, user_input, device=DEVICE)
        print(f"\nGenerated Answer:\n{answer}")
