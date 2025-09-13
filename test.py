from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./distilgpt2-codealpaca")
tokenizer = AutoTokenizer.from_pretrained("./distilgpt2-codealpaca")

inputs = tokenizer("what is a python function?", return_tensors="pt")
outputs = model.generate(**inputs, max_length=100, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

prompt = "Write a Python function that returns the factorial of a number"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

prompt = "Write a Python function that returns the factorial of a number"

inputs = tokenizer(
    prompt,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=50
).to(model.device)

# Generación
outputs = model.generate(
    **inputs,
    max_length=100,
    pad_token_id=tokenizer.eos_token_id,
    do_sample=True,     # activa sampling
    top_k=50,           # solo considera top 50 tokens
    top_p=0.95,         # filtrado nucleus
    temperature=0.7     # creatividad
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))