# Domain-Specific Transformer for Question Answering

This project implements a custom Transformer-based language model for answering Python-related questions using Stack Overflow data.

## Project Structure
- `Afshan_MSDS25075_04_task1.py`: Monolithic file containing all code components.
- `Afshan_MSDS25075_04_allCode.py`: Concatenated code of all project files.
- `train.py`: Training script with causal masking and checkpointing.
- `test.py`: Interactive evaluation script with Top-K/Top-P sampling.
- `model.py`: Custom Transformer architecture (implemented from scratch).
- `data_utils.py`: Data loading, cleaning, and metric functions.
- `weights/`: Directory containing the best model weights (`best_model.pth`).
- `graphs/`: Directory containing loss and accuracy plots.
- `requirements.txt`: Python dependencies.

## Execution Instructions
1. **Training**:
   Ensure `Questions.csv` and `Answers.csv` are in the root directory.
   Run the training script:
   ```bash
   python train.py
   ```
   This will train the model and save the best weights to `weights/best_model.pth`.

2. **Inference (Question Answering)**:
   Run the interactive test script:
   ```bash
   python test.py
   ```
   Follow the prompts to enter a Python question and receive a generated answer.

## Requirements
Install dependencies using:
```bash
pip install -r requirements.txt
```
