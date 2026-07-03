from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import openai

def prepare_context(retriever_docs: List[Document]) -> Document:
    nl = '\n'
    text_context = nl.join(
        [f"Context document {num+1}: {i.page_content.replace(nl, ' ')}" for num, i in enumerate(retriever_docs)]
    )
    return text_context

def get_retriever_context(query_text: str) -> str:
    retriever_docs = retriever.invoke(query_text)
    final_context = prepare_context(retriever_docs)
    return final_context

file_path = "text.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = text_splitter.split_text(text)
docs = [Document(page_content=chunk) for chunk in chunks]

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={'normalize_embeddings': True}
)
vector_db = FAISS.from_documents(docs, embedding_model)

retriever = vector_db.as_retriever(search_kwargs={'k': 10})

YANDEX_CLOUD_FOLDER = "..." # Папка в Яндекс.Облаке
YANDEX_CLOUD_API_KEY = "" # API ключ облака

client = openai.OpenAI(
    api_key=YANDEX_CLOUD_API_KEY,
    base_url="https://ai.api.cloud.yandex.net/v1",
    project=YANDEX_CLOUD_FOLDER
)

system_prompt = """You are an AI Assistant Agent for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
The answer should be in Russian. \
If you don't know the answer, say so politely. \
Keep the answer concise.

Here is the retrieved context: {context}
"""

query_text = "Что такое механизм самовнимания в трансформерах?"

context = get_retriever_context(query_text=query_text)

messages = [{"role": "system", "content": system_prompt.format(context=context)}] + [{"role": "user", "content": query_text}]
assistant_response_llm = client.chat.completions.create(model=f"gpt://{YANDEX_CLOUD_FOLDER}/qwen3-235b-a22b-fp8/latest",
                                                        messages=messages,
                                                        temperature=0)

print(assistant_response_llm.choices[0].message.content)
