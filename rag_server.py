import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from FlagEmbedding import BGEM3FlagModel
from pymilvus import connections, Collection, AnnSearchRequest, WeightedRanker
import qsplit

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and connection state
model = None

import pandas as pd
import os

df = pd.read_csv("rec.csv", header=0)
df_2 = df.copy()
df_2['ID'] = df_2['ID'].str.replace(r'_.*$', '', regex=True)

id_map = {}

for file in os.listdir(os.path.join(os.getcwd(), "md_minzdrav")):
    name = file.replace("КР", "").replace(".md", "")
    illness = df_2[df_2["ID"] == name]["Наименование"].iloc[0]
    id = df[df["Наименование"] == illness]["ID"].iloc[0]
    id_map[int(name)] = id

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager: startup and shutdown events.
    """
    global model
    # Startup: connect to Milvus and load the model
    logger.info("Connecting to Milvus...")
    connections.connect(host='localhost', port='19530')
    logger.info("Loading BGE-M3 model...")
    model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
    logger.info("Model loaded and ready.")

    yield  # The application runs here

    # Shutdown: disconnect from Milvus
    logger.info("Disconnecting from Milvus...")
    connections.disconnect('localhost')
    logger.info("Shutdown complete.")

# Create FastAPI app with lifespan
app = FastAPI(lifespan=lifespan, title="Retrieval API", version="1.0")

# Request/Response models
class RetrieveRequest(BaseModel):
    text: str
    db_type: str

class RetrieveResponse(BaseModel):
    context: str
    doc_name: str

# Helper functions (unchanged from your original code)
def search(model, query_texts, collection_name, output_fields=None, top_k=5):
    collection = Collection(collection_name)
    collection.load()
    embs = model.encode(query_texts, batch_size=32, return_dense=True, return_sparse=True, return_colbert_vecs=False)
    
    dense_vecs = embs['dense_vecs'].tolist()
    sparse_vecs = embs['lexical_weights']
    
    search_params_dense = {"metric_type": "COSINE", "params": {"nprobe": 10}}
    dense_req = AnnSearchRequest(
        data=dense_vecs,
        anns_field="dense_vector",
        param=search_params_dense,
        limit=top_k
    )
    
    search_params_sparse = {"metric_type": "IP"}
    sparse_req = AnnSearchRequest(
        data=sparse_vecs,
        anns_field="sparse_vector",
        param=search_params_sparse,
        limit=top_k
    )
    
    rerank = WeightedRanker(0.7, 0.3)
    results = collection.hybrid_search(
        reqs=[dense_req, sparse_req],
        rerank=rerank,
        limit=top_k,
        output_fields=output_fields
    )
    return results

def retrieve(model, text, db_type="minzdrav"):
    #print(text)
    # First search to get the relevant file
    if db_type == "russco":
        names_coll = "names_russco"
    else:
        names_coll = "names"

    col_names = search(model, [text], names_coll, output_fields=["file"])[0]
    file = [entry['file'] for entry in col_names][0]
    if db_type == "minzdrav":
        db = "rec_" + str(file)
    else:
        db = "rus_" + str(file)
    
    # Split query into chunks
    chunks = qsplit.split(model, text)
    #print(chunks)
    outputs = search(model, chunks, db, output_fields=["text"])
    
    chunk_entries = []
    for chunk_relevant in outputs:
        max_len = 0
        entries = []
        for entry in chunk_relevant:
            entry_text = entry['entity']['text']
            entry_distance = entry['distance']
            if len(entry_text) > max_len:
                max_len = len(entry_text)
            entries.append([entry_text, entry_distance])
    
        large_punish = 0.05
        for entry in entries:
            entry[1] = entry[1] - len(entry[0]) / max_len * large_punish
    
        entries = sorted(entries, key=lambda entry: -entry[1])
        chunk_entries.append(entries)
    
    info = set()
    for i in range(len(chunks)):
        best = chunk_entries[i][0]
        info.add(best[0])
    
    context = ''.join(list(info))
    if db_type == "minzdrav":
        file = id_map[file]
    return context, file

@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_endpoint(request: RetrieveRequest):
    """
    Accepts text and returns the retrieved context.
    """
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        db_type = request.db_type
        context, file = retrieve(model, request.text, db_type)
        print(db_type, file)
        return RetrieveResponse(context=context, doc_name=str(file))
    except Exception as e:
        logger.exception("Error during retrieval")
        raise HTTPException(status_code=500, detail=str(e))

# Optional: health check endpoint
@app.get("/health")
async def health():
    return {"status": "ok"}
