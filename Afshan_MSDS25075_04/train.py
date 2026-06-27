import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from data_utils import QADataset, START_TOKEN, END_TOKEN, SEP_TOKEN, calculate_perplexity, calculate_accuracy
from model import TransformerModel
import matplotlib.pyplot as plt
import os
import math
import tqdm

# 🔹 Configuration
MODEL_NAME = "openai-community/openai-gpt"
MAX_LENGTH = 128
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("weights", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# 🔹 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
special_tokens = {'pad_token': '[PAD]', 'additional_special_tokens': [START_TOKEN, END_TOKEN, SEP_TOKEN]}
tokenizer.add_special_tokens(special_tokens)

# 🔹 Dataset
dataset = QADataset(tokenizer, max_samples=5000, max_length=MAX_LENGTH)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_data, val_data = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

# 🔹 Model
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

# 🔹 Visualization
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
print("✅ Training complete. Graphs saved in graphs/ directory.")