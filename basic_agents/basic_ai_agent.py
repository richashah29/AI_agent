from langchain_ollama import OllamaLLM

# Load AI model from Ollama
llm = OllamaLLM(model="gemma:2b")

print("Welcome to the AI Agent! Ask me anything.")
while True:
    question = input("Your question (or type 'exit' to stop): ")
    if question.lower() == 'exit':
        print("Goodbye!")
        break
    response = llm.invoke(question)
    print("\nAI Response:", response)