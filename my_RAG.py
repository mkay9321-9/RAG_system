import glob
from pathlib import Path

knowledge = {}
filenames = glob.glob("knowledge-base/employees/*")

for filename in filenames:
    name = Path(filename).stem.split(' ')[-1]
    with open(filename, "r", encoding="utf-8") as f:
        knowledge[name.lower()] = f.read()

def get_relevant_context(message):
    text = ''.join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    return [knowledge[word] for word in words if word in knowledge]  

get_relevant_context("Who is lancaster?")   

#LLM call with RAG context
system_message = SYSTEM_PREFIX + get_relevant_context(message)
messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
response = openai.chat.completions.create(model=MODEL, messages=messages)
response.choices[0].message.content

########################################################
#Vector Store
########################################################

#Read documents
from langchain_community.document_loaders import DirectoryLoader
loader = DirectoryLoader("knowledge-base", glob="**/*.md")
documents = loader.load()

#Split documents into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

#Create vector store    
from langchain_chroma import Chroma 
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="chroma_db")
vectorstore.persist()

#Exploring the vector store
retriever = vectorstore.as_retriever()
#number of documents in the vector store
print(vectorstore._collection.count())
#number of dimensions in the vector store
print(vectorstore._collection.get(limit=1, include=["embeddings"])["embeddings"][0].shape)
#number of vectors in the vector store  
print(vectorstore._collection.get(include=['embeddings', 'documents',])['embeddings'].shape)

#Query vector store
from langchain_chroma import Chroma
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
results = vectorstore.similarity_search(query)
print(results)

#Create 3D scatter plot
result = vectorstore._collection.get(include=['embeddings', 'documents',])
vectors = np.array(result['embeddings'])
documents = result['documents']
colors = ['blue'] * len(vectors)

from sklearn.manifold import TSNE
tsne = TSNE(n_components=3, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

import plotly.graph_objects as go

fig = go.Figure(data=[go.Scatter3d(x=reduced_vectors[:, 0], y=reduced_vectors[:, 1], z=reduced_vectors[:, 2], mode='markers', marker=dict(size=5, color=colors, opacity=0.8), text=documents, hoverinfo='text')])
fig.update_layout(title='3D Chroma Vector Store Visualization', scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'))
fig.show()

#Retrieve documents from vector store
from langchain_chroma import Chroma
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
results = vectorstore.similarity_search(query)
print(results)

#RAG Context
def get_rag_context(message):
    return get_relevant_context(message)

#Call LLM with RAG context
def call_llm_with_rag_context(message, history):
    system_message = SYSTEM_PREFIX + get_relevant_context(message)
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    response = openai.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content

call_llm_with_rag_context("Who is lancaster?", [])

#Gradio Interface with RAG context
gr.ChatInterface(fn=call_llm_with_rag_context, type="messages").launch()