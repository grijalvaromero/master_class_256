
# Check if MPS (Apple Silicon/Metal) is available, else fallback to CUDA or CPU
# & "C:\Users\Electronica Digital\AppData\Local\Programs\Python\Python312\scripts\pip.exe" install torch transformers datasets accelerate flask
# setx PATH "C:\Users\Electronica Digital\AppData\Local\Programs\Python\Python312"
# setx PATH "C:\Users\Electronica Digital\AppData\Local\Programs\Python\Python312\scripts\"
#pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118


from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset
import torch
import os
os.environ["WANDB_DISABLED"] = "true"
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Modelo base
model_name = "distilgpt2"
model = AutoModelForCausalLM.from_pretrained(model_name)
model.to(device)
print("Modelo cargado en: ", next(model.parameters()).device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Set the padding token
tokenizer.pad_token = tokenizer.eos_token

# Dataset
dataset = load_dataset("sahil2801/CodeAlpaca-20k")


# Tokenización
def tokenize(batch):
    # Process each example in the batch
    tokenized_inputs = {
        "input_ids": [],
        "attention_mask": [],
        "labels": []
    }
    for i in range(len(batch["instruction"])):
        # Concatenar los campos en un formato tipo "Instruct"
        text = (
            "### Instrucción:\n" + batch["instruction"][i] + "\n\n" +
            ("### Entrada:\n" + batch["input"][i] + "\n\n" if batch["input"][i] else "") +
            "### Respuesta:\n" + batch["output"][i]
        )

        # Tokenizar para CLM
        inputs = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=512
        )
        tokenized_inputs["input_ids"].append(inputs["input_ids"])
        tokenized_inputs["attention_mask"].append(inputs["attention_mask"])
        tokenized_inputs["labels"].append(inputs["input_ids"].copy()) # Labels are the same as input_ids for CLM

    return tokenized_inputs


dataset = dataset.map(tokenize, batched=True)

# Entrenamiento
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=2,
    logging_steps=10,
    save_steps=100,
    remove_unused_columns=False # Keep unused columns
)

trainer = Trainer(
    model=model,
    args=training_args,
    #train_dataset=dataset["train"].select(range(100))
    #train_dataset=dataset["train"]
    train_dataset=dataset["train"].select(range(100))
)
#save losss in array for plot

trainer.train()

# Extract training loss from log history
train_losses = [log['loss'] for log in trainer.state.log_history if 'loss' in log]

print("Training losses:", train_losses)

trainer.train()

# Carpeta donde se guardará el modelo
output_dir = "./distilgpt2-codealpaca"

# Guardar modelo entrenado
trainer.save_model(output_dir)

# Guardar tokenizer también
tokenizer.save_pretrained(output_dir)


