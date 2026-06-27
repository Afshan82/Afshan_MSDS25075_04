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

        # 🔹 Load data
        try:
            questions = pd.read_csv("Questions.csv", encoding="latin1", nrows=max_samples * 2)
            answers = pd.read_csv("Answers.csv", encoding="latin1", nrows=max_samples * 2)
            merged = questions.merge(answers, left_on='Id', right_on='ParentId').head(max_samples)
        except Exception as e:
            print(f"Error loading CSV files: {e}")
            merged = pd.DataFrame(columns=['Title', 'Body_x', 'Body_y'])

        # 🔹 Preprocess inputs and targets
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

def calculate_perplexity(loss):
    return math.exp(loss)

from nltk.translate.bleu_score import sentence_bleu
def calculate_bleu(reference, prediction):
    ref = [reference.split()]
    pred = prediction.split()
    return sentence_bleu(ref, pred)

def calculate_accuracy(preds, labels, pad_id):
    preds = preds.reshape(-1)
    labels = labels.reshape(-1)
    mask = labels != pad_id
    if mask.sum() == 0:
        return 0.0
    correct = (preds == labels) & mask
    return correct.sum().item() / mask.sum().item()