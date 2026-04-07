import os
import csv
import time
import psycopg2
from psycopg2.extras import execute_values
import vertexai
from vertexai.language_models import TextEmbeddingModel
import numpy as np
from dotenv import load_dotenv

load_dotenv()

vertexai.init(project=os.getenv("PROJECT_ID"), location=os.getenv("REGION"))
model = TextEmbeddingModel.from_pretrained("text-embedding-004")

def seed_database(filepath):
    print(f"Starting massive data ingestion for {filepath}...")
    
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        database=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT", 5432)
    )
    cur = conn.cursor()

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter="\t")
        
        batch_size = 500  # Process 500 rows at a time
        current_batch = []
        total_processed = 0

        for row in reader:
            if not row or row[0].startswith("!"):
                continue
            
            # Pad the row to ensure 15 columns
            row = row + [""] * (15 - len(row))
            current_batch.append(row[:15])

            # Once we hit our batch size, process and upload it
            if len(current_batch) >= batch_size:
                process_and_upload_batch(cur, current_batch)
                conn.commit() # Save to DB
                total_processed += len(current_batch)
                print(f"Successfully safely uploaded {total_processed} rows...")
                current_batch = [] # Reset for next batch
                time.sleep(2) # Rest to prevent Vertex AI 503 errors
        
        # Catch any leftover rows at the end of the file
        if current_batch:
            process_and_upload_batch(cur, current_batch)
            conn.commit()
            total_processed += len(current_batch)
            print(f"Finished! Total rows uploaded: {total_processed}")

    cur.close()
    conn.close()

def process_and_upload_batch(cur, rows_data):
    texts = []
    for row in rows_data:
        text = f"Gene: {row[2]}. Function: {row[4]}. Category: {row[8]}. Qualifier: {row[3]}."
        texts.append(text)

    # 1. Get Embeddings (in smaller sub-batches of 50 to be safe)
    embeddings = []
    for i in range(0, len(texts), 50):
        sub_batch = texts[i:i+50]
        # Adding a small retry loop just in case Google hiccups
        try:
            emb = model.get_embeddings(sub_batch)
            embeddings.extend(emb)
        except Exception as e:
            print(f"API hiccup, pausing for 5 seconds... Error: {e}")
            time.sleep(5)
            emb = model.get_embeddings(sub_batch)
            embeddings.extend(emb)
            
        time.sleep(0.5)

    # 2. Prepare data for Bulk Insert
    insert_data = []
    for i, emb in enumerate(embeddings):
        vector = np.array(emb.values)
        norm = np.linalg.norm(vector)
        if norm != 0:
            vector = vector / norm
            
        row = rows_data[i]
        # Append the row data + the text_input + the vector
        insert_data.append(tuple(row) + (texts[i], vector.tolist()))

    # 3. Use execute_values for high-speed bulk database writing
    insert_query = """
        INSERT INTO go_slim_embeddings (
            gene_id, locus, gene_symbol, qualifier, go_term, go_id,
            taxon, aspect, go_slim_category, evidence, with_from,
            reference, annotation_source, gene_product_form, date,
            text_input, embedding
        ) VALUES %s
    """
    execute_values(cur, insert_query, insert_data, template=None, page_size=100)

if __name__ == "__main__":
    # Make sure your file name is correct!
    seed_database("ATH_GO_GOSLIM.txt")