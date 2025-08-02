from flask import Flask, render_template, request
from PIL import Image
import speech_recognition as sr
import pyttsx3
import requests
import threading
import io
import torch
import numpy as np
import easyocr
from transformers import BlipProcessor, BlipForConditionalGeneration, CLIPProcessor, CLIPModel
from newspaper import Article
from dotenv import load_dotenv
import os
import re

# === Load API Keys from .env ===
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERP_API_KEY = os.getenv("SERP_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# === Load models ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
reader = easyocr.Reader(['en'])

app = Flask(__name__)

# === LLM (Groq) ===
def ask_groq(question, context=""):
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama3-8b-8192",
        "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": question}
        ],
        "temperature": 0.7
    }
    response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        return format_ranked_list(response.json()["choices"][0]["message"]["content"])
    else:
        return f"Groq API error: {response.status_code}"

# === Format numbered lists from inline or block ===
def format_ranked_list(text):
    lines = text.split('\n')
    ranked_lines = [line for line in lines if re.match(r"^\d+\.\s", line.strip())]
    if len(ranked_lines) >= 3:
        return "\n".join(ranked_lines)

    inline_items = re.findall(r"\d+\.\s[^\d]+?(?=\s\d+\.|$)", text)
    if len(inline_items) >= 3:
        return "\n".join([item.strip() for item in inline_items])

    return text

# === TTS ===
engine = pyttsx3.init()
def speak(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run).start()

# === Voice input ===
recognizer = sr.Recognizer()
def get_voice_input():
    with sr.Microphone() as source:
        print("Listening...")
        audio = recognizer.listen(source)
        try:
            return recognizer.recognize_google(audio)
        except:
            return "Could not understand audio."

# === Image Understanding ===
def analyze_image(image):
    try:
        image = image.convert("RGB")
        image_np = np.array(image)

        # 1. BLIP captioning
        inputs = blip_processor(images=image, return_tensors="pt").to(device)
        caption_ids = blip_model.generate(**inputs)
        caption = blip_processor.decode(caption_ids[0], skip_special_tokens=True)

        # 2. OCR text detection
        ocr_result = reader.readtext(image_np)
        detected_texts = [entry[1] for entry in ocr_result]
        text_combined = ", ".join(detected_texts)

        # 3. CLIP identity match
        known_names = [
            "Rohit Sharma", "Virat Kohli", "Elon Musk", "Cristiano Ronaldo", "Narendra Modi",
            "Taylor Swift", "Bill Gates", "a businessman", "a cricketer", "a singer", "a prime minister"
        ]
        clip_inputs = clip_processor(text=known_names, images=image, return_tensors="pt", padding=True).to(device)
        outputs = clip_model(**clip_inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        best_match = known_names[probs.argmax().item()]

        final_context = f"Image Caption: {caption}. OCR Text: {text_combined}. Best Visual Match: {best_match}."
        return final_context
    except Exception as e:
        print("Image analysis failed:", e)
        return "Failed to analyze image."

# === Enhanced Live Info (SERP + Article Scraping) ===
def search_serpapi(query):
    try:
        if "2025" not in query.lower():
            query += " July 2025"

        params = {
            "q": query,
            "api_key": SERP_API_KEY,
            "engine": "google",
            "tbs": "qdr:d"
        }
        resp = requests.get("https://serpapi.com/search", params=params)
        data = resp.json()

        if "answer_box" in data:
            return format_ranked_list(data["answer_box"].get("snippet") or data["answer_box"].get("answer"))
        elif "organic_results" in data and data["organic_results"]:
            result = data["organic_results"][0]
            snippet = result.get("snippet", "")
            link = result.get("link", "")
            if snippet.endswith("...") and link:
                article = Article(link)
                article.download()
                article.parse()
                return format_ranked_list(article.text[:400])
            return format_ranked_list(snippet)
        return "No recent live data found."
    except Exception as e:
        print("SERP error:", e)
        return "Could not fetch live info."

# === Main Route ===
@app.route("/", methods=["GET", "POST"])
def index():
    response = ""
    if request.method == "POST":
        question = request.form.get("text_input")
        image = request.files.get("image_input")

        if not question:
            question = get_voice_input()

        context = ""
        if image:
            try:
                img = Image.open(io.BytesIO(image.read()))
                context = analyze_image(img)
            except Exception as e:
                print("Image error:", e)
                context = "Failed to read image."

        if any(word in question.lower() for word in ["live score", "cricket", "football", "match", "sports"]):
            response = search_serpapi(question + " site:espncricinfo.com OR site:goal.com OR site:flashscore.com")
        elif any(word in question.lower() for word in ["weather", "news", "latest", "who won", "today"]):
            response = search_serpapi(question)
        else:
            response = ask_groq(question, context)

        speak(response)

    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)
