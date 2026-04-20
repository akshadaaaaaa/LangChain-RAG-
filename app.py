import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

#Loading API key
load_dotenv()

#Step1: Connect to LLM
#Connect to Groq LLM through LangChain
# Create the LLM — this is our connection to Groq's API
# ChatGroq is LangChain's connector specifically for Groq
# model_name tells it which LLM to use on Groq's servers
llm = ChatGroq(
    groq_api_key = os.getenv("GROQ_API_KEY"),
    model_name = "llama-3.3-70b-versatile"
)

#Step 2: Loading document
# TextLoader reads your file — same as our load_document() function
# but LangChain built it for you
loader = TextLoader("document.txt", encoding = "utf-8")
documents = loader.load()
print(f"Loaded {len(documents)} document")

#Step 3: Split into chunks
# RecursiveCharacterTextSplitter is smarter than our manual chunker
# it tries to split on paragraphs first, then sentences, then characters
# so chunks are more meaningful — less cutting mid-sentence
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap= 50
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

#Step 4: Embed and store
# HuggingFaceEmbeddings — same model we used before, all-MiniLM-L6-v2
# Chroma — same ChromaDB we used before
# but LangChain connects them for you in one line
embeddings = HuggingFaceEmbeddings(
    model_name ="all-MiniLM-L6-v2"
)
vectorstore = Chroma.from_documents(chunks,embeddings) #this step calls the .encode()
print("Stored chunks in ChromaDB")

#Step 5: Create Retriever
# retriever = the search component
# k=3 means return top 3 most similar chunks
#retreiver embeds the question and searches ChromaDB and returns top 3 chunks and
# those chunks go in prompt
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

#Step 6: Create RAG chain
# RetrievalQA is LangChain's built-in RAG chain
# it automatically: retrieves chunks → builds prompt → calls LLM → returns answer
# chain_type="stuff" means stuff all chunks into one prompt
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type ="stuff",
    retriever = retriever,
    return_source_documents=True
)

#Step 7: Ask quetsions
question = "What are the main benefits of AI in financial services?"
result = qa_chain.invoke({"query": question})   #when you call this LangChain passes your question to the retriever

print(f"\n Question:{question}")
print(f"Answer: {result['result']}")
print(f"Sources used : {len(result['source_documents'])} chunks")
for i, doc in enumerate(result['source_documents']):
    print(f"Chunks {i+1}: {doc.page_content[:150]}...")

#Test to check if working
# Build the messages list
# SystemMessage = system prompt, sets behaviour, invisible to user
# HumanMessage = the user's actual question

# messages = [
#     SystemMessage(content ="You are a helpful AI assistant"),
#     HumanMessage(content = "What is machine Learning in 2 sentences")
# ]


# # Send to LLM and get response
# # .invoke() sends the messages and waits for the full response
# # response.content extracts just the text
# response = llm.invoke(messages)
# print(response.content)