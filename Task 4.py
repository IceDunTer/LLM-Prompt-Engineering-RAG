import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

def getCosineSimilarity(embeddings):    
    for i in range(len(embeddings)):
        scores = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
        print(f"\nМатрица косинусного сходства (размер {scores.shape}):\n{scores.cpu().numpy()}")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

file_path = "text.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 400,
    chunk_overlap = 50,
    length_function = len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = text_splitter.split_text(text)
print(f"Текст разбит на {len(chunks)} чанков.\n")

embeddings = model.encode(chunks, convert_to_tensor=True)

# getCosineSimilarity(embeddings)
