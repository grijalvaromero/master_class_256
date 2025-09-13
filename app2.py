from flask import Flask, render_template, request, jsonify
from gpt4all import GPT4All

app = Flask(__name__)

model = GPT4All("orca-mini-3b-gguf2-q4_0.gguf")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")

   
    with model.chat_session():
        response = model.generate(user_message, max_tokens=200)

   
    if response.strip().lower() == user_message.strip().lower():
        response = "Lo siento, no te he entendido. ¿Puedes reformular tu pregunta?"

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
