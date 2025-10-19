from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch
from torch.utils.data import Dataset
import pandas as pd
import os

# Configuration
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "fine_tuned_model" 
DATA_PATH = "processed_data/processed_data.pkl"
NUM_LABELS = 3  # Gauche, Centre, Droite

class BiasDataset(Dataset):
    def __init__(self, data):
        self.input_ids = data['input_ids'].tolist()
        self.attention_mask = data['attention_mask'].tolist()
        self.labels = data['label'].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.input_ids[idx], dtype=torch.long),
            'attention_mask': torch.tensor(self.attention_mask[idx], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def fine_tune_model():
    # Verify data file exists
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found at {DATA_PATH}. Run prepare_data.py first.")

    # Create output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Load data
    data = pd.read_pickle(DATA_PATH)
    train_data = data.sample(frac=0.8, random_state=42)
    val_data = data.drop(train_data.index)

    train_dataset = BiasDataset(train_data)
    val_dataset = BiasDataset(val_data)

    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Configure LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_lin", "v_lin"],
        lora_dropout=0.1,
        bias="none"
    )
    model = get_peft_model(model, lora_config)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=8,  # Reduced for Colab compatibility
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        load_best_model_at_end=True,
        # Removed gradient_checkpointing=True
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # Train the model
    print("Starting fine-tuning...")
    trainer.train()
    print("Fine-tuning completed.")

    # Merge LoRA weights into the base model
    model = model.merge_and_unload()

    # Save the model and tokenizer
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model and tokenizer saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    fine_tune_model()