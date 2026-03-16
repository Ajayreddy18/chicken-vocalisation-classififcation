import pyttsx3
import numpy as np
import speech_recognition as sr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json

# Load data from JSON file
try:
    with open('poultry_data.json', 'r', encoding='utf-8') as f:
        poultry_data = json.load(f)
except FileNotFoundError:
    print("Error: 'poultry_data.json' not found. Please create this file.")
    exit()
except json.JSONDecodeError:
    print("Error: Could not decode JSON from 'poultry_data.json'. Check the file format.")
    exit()

chunks = [item['question'] + '. ' + item['answer'] for item in poultry_data]

# Text-to-speech engine
engine = pyttsx3.init()
def speak(text):
    print("Bot:", text)
    engine.say(text)
    engine.runAndWait()

# Voice recognizer
recognizer = sr.Recognizer()
def listen():
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = recognizer.listen(source, timeout=5)
            query = recognizer.recognize_google(audio)
            print("You:", query)
            return query
        except sr.WaitTimeoutError:
            speak("No voice detected. Please try again.")
        except sr.UnknownValueError:
            speak("Sorry, I didn’t catch that. Could you repeat?")
        except sr.RequestError:
            speak("Voice recognition service is unavailable.")
    return ""

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_embeddings = model.encode(chunks)

def get_best_chunk(user_query):
    query_embedding = model.encode([user_query])
    similarities = cosine_similarity(query_embedding, chunk_embeddings)
    best_idx = np.argmax(similarities)
    best_score = similarities[0][best_idx]
    if best_score > 0.5:
        return poultry_data[best_idx]['answer']
    else:
        return "Sorry, I couldn't find anything relevant."

# Main chat loop
speak("Welcome to Poultry Assistant. Ask your question about poultry. Say 'bye' to exit.")
while True:
    user_input = listen()
    if user_input == "":
        
        continue  # Listen again if error occurred

    user_input_lower = user_input.lower()
    if any(exit_word in user_input_lower for exit_word in ['exit', 'quit', 'bye']):
        speak("Thank you for using the Poultry Assistant. Wishing you success in your farming journey. Goodbye!")
        break

    result = get_best_chunk(user_input)
    speak(result)