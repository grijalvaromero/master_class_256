from flask import Flask, render_template, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from difflib import SequenceMatcher
app = Flask(__name__)

# Cargar modelo y tokenizer
model = AutoModelForCausalLM.from_pretrained("./distilgpt2-codealpaca")
tokenizer = AutoTokenizer.from_pretrained("./distilgpt2-codealpaca")


def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()



@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")

    # Tokenizar entrada
    inputs = tokenizer(user_message, return_tensors="pt")

    # Generar respuesta
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=200,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    if similar(response, user_message) > 0.8:
        response = "Lo siento, no te he entendido."
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
