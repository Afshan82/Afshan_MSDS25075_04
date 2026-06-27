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