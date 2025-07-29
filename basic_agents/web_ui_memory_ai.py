# Basic AI Agent with Web UI
import streamlit as st
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Load gemma:2b model from Ollama
llm = OllamaLLM(model="gemma:2b")

# Initialize Memory for Chat History
if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatMessageHistory() 

# Defining the prompt template
prompt = PromptTemplate(
    input_variables=["chat_history", "question"],
    template = "Previous conversation:\n{chat_history}\n\nCurrent question: {question}\n\nAI Answer:"
)

# Function to handle user input and AI response with chat history
def run_chain(question):
    # Retrieving chat history
    chat_history_text = "\n".join([f"{msg.type.capitalize()}: {msg.content}" for msg in st.session_state.chat_history.messages])

    # Generating the AI response
    response = llm.invoke(prompt.format(chat_history=chat_history_text, question=question))

    # Store the new user input and AI response in chat history
    st.session_state.chat_history.add_user_message(question)
    st.session_state.chat_history.add_ai_message(response)

    return response

# Streamlit Web UI for AI Agent with Memory
st.title("💻 AI Chatbot with Memory")
st.write("🤖 Ask me anything!")

user_input = st.text_input("Your question:")
# Checks if user inputted something
if user_input:
    response = run_chain(user_input)
    st.write(f"YOU:   {user_input}")
    st.write(f"AI:   {response}")

# Display chat history
st.subheader("📜 Chat History")
for msg in st.session_state.chat_history.messages:
    st.write(f"{msg.type.capitalize()}: {msg.content}")