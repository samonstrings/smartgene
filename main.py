from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
import os
from dotenv import load_dotenv
import psycopg2
import csv
import vertexai
from vertexai.language_models import TextEmbeddingModel
import numpy as np

# -------------------- INIT --------------------

app = FastAPI()
load_dotenv()

vertexai.init(
    project=os.getenv("PROJECT_ID"),
    location=os.getenv("REGION")
)

model = TextEmbeddingModel.from_pretrained("text-embedding-004")

# -------------------- DB --------------------

def get_conn():
    """Connect via AlloyDB proxy (127.0.0.1:5432)"""
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        database=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT", 5432)
    )

# -------------------- EMBEDDING --------------------

def get_embeddings_batch(texts, batch_size=50):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        emb = model.get_embeddings(batch)
        all_embeddings.extend(emb)
    return all_embeddings

# -------------------- UPLOAD --------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    print("UPLOAD ENDPOINT HIT")
    print("File received:", file.filename)
    conn = get_conn()
    cur = conn.cursor()

    content = await file.read()
    lines = content.decode("utf-8").splitlines()
    reader = csv.reader(lines, delimiter="\t")
    
    MAX_ROWS = 324250  # Only top 100 rows
    count = 0

    texts = []
    rows_data = []

    for row in reader:
        if not row or row[0].startswith("!"):
            continue
        if count >= MAX_ROWS:
            break
        row = row + [""] * (15 - len(row))  # Ensure 15 columns

        try:
            gene_id, locus, gene_symbol, qualifier, go_term, go_id, \
            taxon, aspect, go_slim, evidence, with_from, reference, \
            annotation_source, gene_product_form, date = row[:15]

            text = f"Gene: {gene_symbol}. Function: {go_term}. Category: {go_slim}. Qualifier: {qualifier}."

            texts.append(text)
            rows_data.append([
                gene_id, locus, gene_symbol, qualifier, go_term, go_id,
                taxon, aspect, go_slim, evidence, with_from,
                reference, annotation_source, gene_product_form, date
            ])
            count += 1
        except Exception as e:
            print("Skipping row:", e)
            continue

    print(f"Processing only {count} rows")

    if not texts:
        cur.close()
        conn.close()
        return {"status": "no valid rows found"}

    embeddings = get_embeddings_batch(texts)

    for i, emb in enumerate(embeddings):
        vector = np.array(emb.values)
        norm = np.linalg.norm(vector)
        if norm != 0:
            vector = vector / norm

        row = rows_data[i]

        cur.execute(
            """
            INSERT INTO go_slim_embeddings (
                gene_id, locus, gene_symbol, qualifier, go_term, go_id,
                taxon, aspect, go_slim_category, evidence, with_from,
                reference, annotation_source, gene_product_form, date,
                text_input, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CAST(%s AS vector))
            """,
            (
                row[0], row[1], row[2], row[3], row[4], row[5],
                row[6], row[7], row[8], row[9], row[10],
                row[11], row[12], row[13], row[14],
                texts[i], vector.tolist()
            )
        )

    conn.commit()
    cur.close()
    conn.close()

    return {"status": "uploaded", "rows": len(texts)}

# -------------------- SEARCH --------------------

# -------------------- SEARCH --------------------

@app.get("/search")
def search(q: str):
    conn = get_conn()
    cur = conn.cursor()

    query_text = f"Function: {q}"
    emb = model.get_embeddings([query_text])[0].values
    emb = np.array(emb)
    norm = np.linalg.norm(emb)
    if norm != 0:
        emb = emb / norm

    # Use a CTE and ROW_NUMBER to get distinct genes while preserving vector ranking
    cur.execute(
        """
        WITH RankedResults AS (
            SELECT gene_id, gene_symbol, go_term, go_id, qualifier,
                   embedding <-> CAST(%s AS vector) AS distance,
                   ROW_NUMBER() OVER(
                       PARTITION BY gene_symbol 
                       ORDER BY embedding <-> CAST(%s AS vector)
                   ) as rn
            FROM go_slim_embeddings
        )
        SELECT gene_id, gene_symbol, go_term, go_id, qualifier, distance
        FROM RankedResults
        WHERE rn = 1
        ORDER BY distance
        LIMIT 10
        """,
        (emb.tolist(), emb.tolist())
    )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Return structured JSON with the new columns added!
    results = [
        {
            "gene_id": r[0], 
            "gene_symbol": r[1], 
            "go_term": r[2], 
            "go_id": r[3],        # Added index 3
            "qualifier": r[4],    # Added index 4
            "distance": r[5]      # Shifted distance to index 5
        }
        for r in rows
    ]
    return JSONResponse(content=results)

# -------------------- UI --------------------

@app.get("/")
def home():
    return FileResponse("templates/index.html")