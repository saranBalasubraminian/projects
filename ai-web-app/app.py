from flask import Flask, render_template, request, jsonify
import numpy as np
import re
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
app = Flask(__name__)

# -------- ML MODEL --------
X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([10,25,35,60,70,85,95,110,130,150])

poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

# -------- CHAT DATA --------
questions = ["hello", "how are you", "what is your name", "what is ai"]
answers = [
    "Hey there! 😊",
    "I'm doing great! 😄",
    "I'm your AI assistant 🤖",
    "AI means Artificial Intelligence 🧠"
]

vectorizer = TfidfVectorizer()
X_chat = vectorizer.fit_transform(questions)

# -------- MEMORY --------
memory = {}

# -------- ROUTES --------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user = request.json["message"].lower().strip()

    # ---- MEMORY ----
    if any(k in user for k in ["my name", "name", "i am ", "my self "]):
        name = user.replace("my name is", "").strip()
        memory["name"] = name
        return jsonify({"reply": f"Nice to meet you {name}! 😊"})

    if "what is my name" in user:
        if "name" in memory:
            return jsonify({"reply": f"Your name is {memory['name']} 🙂"})
        else:
            return jsonify({"reply": "I don't know your name yet 😅"})

    # ---- ML ----
    if any(k in user for k in ["mark", "marks", "study", "score", "predict"]):
        match = re.search(r'\d+', user)

        try:
            if match:
                hours = float(match.group())
            else:
                return jsonify({"reply": "How many hours did you study?"})

            pred = model.predict(poly.transform([[hours]]))
            return jsonify({"reply": f"You may score around {pred[0]:.2f} marks 🎯"})
        except:
            return jsonify({"reply": "Enter a valid number 😅"})

    # ---- NLP ----
    user_vec = vectorizer.transform([user])
    similarity = cosine_similarity(user_vec, X_chat)

    if similarity.max() < 0.3:
        return jsonify({"reply": "I don't understand that yet 😅"})
    else:
        index = similarity.argmax()
        return jsonify({"reply": answers[index]})

# -------- RUN --------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port)