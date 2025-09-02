<p><img src=img/header-3.jpg></p>

<p><center>Langchain with Ollama on Kuberetes</center></p>

<p>
LangChain is an open source framework that allows developers to build applications integrated with Large Language Models (LLMs) through its unified interface. It provides high-level abstractions to connect LLMs with external data sources and services via APIs, enabling more powerful and flexible AI-driven applications.
</p>
<p>
In this article, we will set up a LangChain pod on Kubernetes, upload and run example applications, and connect it with an Ollama pod. The Ollama pod enables LangChain to communicate with the model and retrieve results.
</p>

### 1. Langchain components

<p>Before diving into LangChain with Ollama on Kubernetes, it’s important to first understand the core components of LangChain.</p>


- LLM Wrappers
- Prompt Templates
- Chains
- Agents
- Memory


<p><img src=img/langchain-diagram.jpg></p>

- LLM Wrappers
  
It's the interfrace for building the LLM models for different application like OpenAI or Ollama<br>
Types of Wrappers in Ollama (LangChain Integration):<br>

A- LLM Wrapper (Ollama)<br>
text-in → text-out interactions with a model<br>

```
from langchain_community.llms import Ollama

# Connect to remote Ollama instance by IP and port
llm = Ollama(model="llama2",base_url="http://localhost:11434"
)
response = llm.invoke("What is LangChain?")
print(response)
```

B- Chat Model Wrapper (ChatOllama)<br>
Handles multi-turn conversations with structured messages (roles: system, user, assistant).<br>

```
from langchain_community.chat_models import ChatOllama
from langchain.schema import HumanMessage

# Connect to remote Ollama instance by IP and port
chat = ChatOllama(
    model="mistral",
    base_url="http://192.168.1.50:11434"
)

response = chat.invoke([HumanMessage(content="Explain RAG in simple terms.")])
print(response.content)
```

C- Embeddings Wrapper (OllamaEmbeddings)<br>
Generates vector embeddings from text using Ollama models. It's useful for RAG (Retrieval-Augmented Generation). Semantic search<br>

```
from langchain_community.embeddings import OllamaEmbeddings

# Connect to remote Ollama instance by IP and port
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://192.168.1.50:11434"
)

vector = embeddings.embed_query("What is LangChain?")
print(len(vector), vector[:5])  # Vector size and sample values
```

- Prompt Templates

   In LangChain, a Prompt Template is a way to structure and format the input you send to a language model.

   Types of Prompt Templates in LangChain
   PromptTemplate → for simple text.<br>
   ChatPromptTemplate → for chat-style messages with roles (system, user, assistant).<br>
   FewShotPromptTemplate → for giving multiple examples before the task.<br>
   StructuredPromptTemplate → when you need more complex formatting.<br>

```
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Connect to Ollama (local or remote via base_url)
#llm = Ollama(model="llama2")  
llm = Ollama(model="llama2", base_url="http://192.168.1.50:11434")

# Define a Prompt Template with a placeholder
prompt = PromptTemplate(
    input_variables=["language", "sentence"],
    template="Translate the following sentence into {language}:\n\n{sentence}"
)

# Build a chain with the LLM + template
chain = LLMChain(llm=llm, prompt=prompt)

# Run the chain with dynamic inputs
response = chain.run({"language": "French", "sentence": "How are you doing today?"})
print(response)
```

- Chain
A Chain is simply a pipeline that links together components like:<br>
Prompt Templates → structure the input<br>
LLMs (Ollama, OpenAI, etc.) → generate responses<br>
Parsers / Tools → process or use the output<br>

```
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# First: Use Ollama as LLM
#llm = Ollama(model="llama2")
llm = Ollama(model="llama2", base_url="http://192.168.1.50:11434")

# Second: Define a prompt template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short summary about {topic}."
)

# Third: Create a chain (Prompt + Ollama)
chain = LLMChain(llm=llm, prompt=prompt)

# Fourth: Run the chain with dynamic input
response = chain.run({"topic": "LangChain framework"})
print(response) 
```
- Agents

An Agent is an LLM-driven decision maker.<br>
Instead of just answering a question, the agent decides which tools to use to solve a task.<br>

Tools can be:<br>
Calculators (math problems)<br>
Search engines (fetch fresh info)<br>
Vector DB retrievers (RAG)<br>
Custom APIs (your business logic)<br>

```
from langchain_community.llms import Ollama
from langchain.agents import initialize_agent, AgentType, load_tools

#llm = Ollama(model="llama2")
llm = Ollama(model="llama2", base_url="http://192.168.1.50:11434")

# Load multiple tools
tools = load_tools(
    ["llm-math", "wikipedia", "python_repl"],
    llm=llm
)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# The agent can now decide which tool to use
response = agent.run("Who is the president of Canada squared?")
print(response)

```

- Memory
Memory in LangChain enables conversations with LLMs to maintain context by storing and recalling previous interactions.

```
from langchain_community.chat_models import ChatOllama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Connect to your Ollama model
llm = ChatOllama(
    model="mistral",  
    base_url="http://192.168.1.50:11434"  # Replace with your Ollama server IP + port
)

# Add memory to store the chat history
memory = ConversationBufferMemory(return_messages=True)

# Create a conversation chain with memory
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# Start chatting
print(conversation.predict(input="Hello, my name is Sarah."))  
# → LLM responds and remembers your name

print(conversation.predict(input="What is my name?"))  
# → LLM recalls "Sarah" from memory

print(conversation.predict(input="Do you remember what I said at the beginning?"))  
# → LLM recalls your first message
```
### 2. Build Ollama LLM with Langchain on Kubernetes

<p>
In this article, we will work with two pods. The first pod is for Ollama, which we previously set up in an earlier article: <a href="https://github.com/alaasalmo/ollama-kubernetes">ollama-kubernetes</a>. There, we explained how to deploy the Ollama pod along with its GUI on Kubernetes.

In this article, we will create a new pod for LangChain. The goal is to upload and run scripts within this pod, then retrieve results by connecting to the Ollama pod. Please refer to the diagram provided for an overview of the architecture.

We will first build LangChain as a Docker image and then deploy it as a pod on Minikube. We chose Minikube because it allows us to run a single-node Kubernetes cluster locally on a laptop or physical machine. However, the same setup can also be deployed on a full Kubernetes cluster, which supports multi-node environments for scaling beyond two servers.
</p>
<p><img src="img/langchain-kubernetes.jpg"></p>

- Build the docker
  We need to build the docker and push it to Docker hub
  ```
  docker build -t langchain:1.0.0.0 .
  docker images
  docker tag <image-id> alaasalmo/langchain:1.0.0.0
  docker push alaasalmo/langchain:1.0.0.0 
  ```
- Build the Pod 
  after we build the docker, we can go to minikube to start it and deply the langchain pod

  ```
  minikube start --vm-driver=hyperv --memory 9216 --cpus 4
  kubectl get pods
  ``` 

  The pod of Ollama <a href="https://github.com/alaasalmo/ollama-kubernetes">ollama-kubernetes</a>
  
Deploy Ollama pod
  ```
  kubectl apply -f storage/pv.yaml
  kubectl apply -f storage/pvc.yaml

  kubectl apply -f ollama/ollama-deployment.yaml
  kubectl get deploy
  kubectl get pods
  ```
Note: Depending on the model size, you may need to increase the pod’s memory allocation in the YAML configuration. Since each model has different resource requirements, refer to the <a href="https://ollama.com/search">Ollama model search</a>
 to find the model best suited for your needs.

<p><img src="img/memory-size.jpg"></p>

Deploy Lanchaing pod

The pod of <a href="langchain/">langchain</a>
 ```
 minikube ssh
 sudo mkdir -p /langchain/script
 sudo chmod 777 /langchain/script
 exit 
 ```

 ```
 kubectl apply -f langchain/pv.yaml
 kubectl apply -f langchain/pvc.yaml
 kubectl apply -f langchain/langchain-deployment.yaml
 kubectl apply -f langchain/langchain-service.yaml
 ```


### 3. Langchain examples on lanchain pod

In this part, we need to upload the files to pod and run the files on the pod

- The first three files, work with langchain and Ollama<br>

  <a href="scripts/">scripts</a>
  
  <a href="scripts/lang-chain-1.py">lang-chain-1.py</a>
  ```
  kubectl cp scripts/lang-chain-1.py $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}'):/app/scripts/

  kubectl exec -it $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}') -- python /app/scripts/lang-chain-1.py
  ```
  <a href="scripts/lang-chain-2.py">lang-chain-2.py</a>
  ```
  kubectl cp scripts/lang-chain-2.py $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}'):/app/scripts/

  kubectl exec -it $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}') -- python /app/scripts/lang-chain-2.py
  ```

  <a href="scripts/lang-chain-3.py">lang-chain-3.py</a>
  ```
  kubectl cp scripts/lang-chain-3.py $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}'):/app/scripts/

  kubectl exec -it $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}') -- python /app/scripts/lang-chain-3.py 
  ```
- The second set of files works with LangChain, Ollama, and ChromaDB. In this article, we will focus on ChromaDB. We will only provide the script to demonstrate the status.If you would like to implement both examples, you need to set up ChromaDB first. For details on building ChromaDB, please refer to my previous RAG article: <a href="https://github.com/alaasalmo/ollama-rag-kubernetes">ollama-rag-kubernetes</a>.

  <a href="scripts/lang-chain-4.py">lang-chain-4.py</a>
  ```
  kubectl cp scripts/lang-chain-4.py $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}'):/app/scripts/

  kubectl exec -it $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}') -- python /app/scripts/lang-chain-4.py 
  ```
  <a href="scripts/lang-chain-5.py">lang-chain-5.py</a>
  ```
  kubectl cp scripts/lang-chain-5.py $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}'):/app/scripts/

  kubectl exec -it $(kubectl get pods -l app=langchain -o jsonpath='{.items[0].metadata.name}') -- python /app/scripts/lang-chain-5.py 
  ```
