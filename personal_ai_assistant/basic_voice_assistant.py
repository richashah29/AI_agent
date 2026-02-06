import speech_recognition as sr  # Must have portaudio and pyaudio installed
import pyttsx3
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Load AI model from Ollama
llm = OllamaLLM(model="gemma:2b")

# Initialize Memory for Chat History
chat_history = ChatMessageHistory()

# Initialize Text-to-Speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# Speech Recognition setup
recognizer = sr.Recognizer()

# Function to talk
def talk(text):
    engine.say(text)
    engine.runAndWait()

# Function to listen to user input
def listen():
    with sr.Microphone() as source:
        print("\nListening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)
    try:
        query = recognizer.recognize_google(audio)
        print(f"\nYou said: {query}")
        return query.lower()
    except sr.UnknownValueError:
        print("Sorry, I did not understand that. Please try again!")
        return ""
    except sr.RequestError:
        print("Speech recognition service is unavailable. Please check your internet connection.")

# Defining the prompt template
prompt = PromptTemplate(
    input_variables=["chat_history", "question"],
    template = "Previous conversation:\n{chat_history}\n\nCurrent question: {question}\n\nAI Answer:"
)

# Function to handle AI responses
def run_chain(question):
    # Retrieving chat history
    chat_history_text = "\n".join([f"{msg.type.capitalize()}: {msg.content}" for msg in chat_history.messages])

    # Generating the AI response
    response = llm.invoke(prompt.format(chat_history=chat_history_text, question=question))

    # Store the user input and AI response in chat history
    chat_history.add_user_message(question)
    chat_history.add_ai_message(response)
    
    return response

# Main Loop for Voice Assistant
talk("Hello! I am your AI Voice Assistant. Ask me anything.")
while True:
    question = listen()
    if "exit" in question or "stop" in question:
        talk("Goodbye! Have a great day!")
        break
    if question:
        response = run_chain(question)
        print(f"\nAI Response: {response}")
        talk(response if response.strip() else "Sorry, I didn't get that.") # Speak the response