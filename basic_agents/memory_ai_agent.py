from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Load gemma:2b model from Ollama
llm = OllamaLLM(model="gemma:2b")

# Initialize Memory for Chat History
chat_history = ChatMessageHistory()

# Defining the prompt template
prompt = PromptTemplate(
    input_variables=["chat_history", "question"],
    template = "Previous conversation:\n{chat_history}\n\nCurrent question: {question}\n\nAI Answer:"
)

# Function to handle user input and AI response with chat history
def run_chain(question):
    # Retrieving chat history
    chat_history_text = "\n".join([f"{msg.type.capitalize()}: {msg.content}" for msg in chat_history.messages])

    # Generating the AI response
    response = llm.invoke(prompt.format(chat_history=chat_history_text, question=question))

    # Update chat memory
    chat_history.add_user_message(question)
    chat_history.add_ai_message(response)

    return response

# Interative CLI Chatbot
print("\nAI chatbot with memory")
print("Type 'exit' to stop the conversation.\n")

while True:
    user_input = input("\n\nYour prompt: ")
    if user_input.lower() == 'exit':
        print("\nGoodbye!")
        break

    response = run_chain(user_input)
    print(f"\nAI Response: {response}")