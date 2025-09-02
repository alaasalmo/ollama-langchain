from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate

llm = Ollama(model="llama3.2:1b",base_url="http://ollama-service-internal:11434/")

# Create a prompt template with 'country' as the topic
prompt = PromptTemplate(
    input_variables=["country"],
    template="What is the capital of {country}?"
)

# Format the prompt with your country
formatted_prompt = prompt.format(country="France")
answer = llm.invoke(formatted_prompt)

print("Prompt:", formatted_prompt)
print("Answer:", answer)
