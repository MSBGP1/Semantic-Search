import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()

collection = client.create_collection(name="demo_docs")

docs = [
    "India is world's 7th largest country by population",
    "Messi is an G.O.A.T footballer who visited india few days ago",
    "FastAPI is very efficient framework for building APIs",
    "Mayank Singh Bisen is working in GammaEdge Technologies Pvt. Ltd.",
    "Ronaldo is an Footballer",
    "Ronaldo is from Portugal",
    "Ronaldo and Messi both are great footballer"
]

embeddings = model.encode(docs).tolist()

collection.add(
    documents = docs,
    embeddings = embeddings,
    ids = [str(i) for i in range(len(docs))]
)

print("Documents Stored Successfully!")

query = input("enter your query : ")
query_embedding = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\nQuery:", query)
print("Results:")
for doc in results["documents"][0]:
    print(doc)

