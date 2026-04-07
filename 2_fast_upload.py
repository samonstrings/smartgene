import os
import csv
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()

def fast_upload(csv_filepath, start_row=0):
    print("Connecting to AlloyDB...")
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            database=os.getenv("DB_NAME", "postgres"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD"),
            port=os.getenv("DB_PORT", 5432)
        )
        cur = conn.cursor()
        print(f"Successfully connected! Reading {csv_filepath}...")
        if start_row > 0:
            print(f"⏩ Fast-forwarding... skipping the first {start_row} rows.")
    except Exception as e:
        print(f"Failed to connect to database: {e}")
        return
    
    batch_size = 5000 
    insert_data = []
    total_uploaded = 0
    skipped_rows = 0

    with open(csv_filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        
        for index, row in enumerate(reader):
            # The Magic Skip: Ignore rows until we hit our target
            if index < start_row:
                skipped_rows += 1
                continue
                
            if not row:
                continue
                
            insert_data.append(tuple(row))
            
            if len(insert_data) >= batch_size:
                push_to_db(cur, insert_data)
                conn.commit()
                total_uploaded += len(insert_data)
                print(f"⚡ Flashed {total_uploaded} NEW rows into AlloyDB (after skipping {skipped_rows})...")
                insert_data = []
        
        # Catch any remaining rows at the end of the file
        if insert_data:
            push_to_db(cur, insert_data)
            conn.commit()
            total_uploaded += len(insert_data)
            print(f"✅ Upload Complete! {total_uploaded} total new rows permanently saved.")

    cur.close()
    conn.close()

def push_to_db(cur, data_batch):
    insert_query = """
        INSERT INTO go_slim_embeddings (
            gene_id, locus, gene_symbol, qualifier, go_term, go_id,
            taxon, aspect, go_slim_category, evidence, with_from,
            reference, annotation_source, gene_product_form, date,
            text_input, embedding
        ) VALUES %s
    """
    execute_values(cur, insert_query, data_batch, template=None, page_size=5000)

if __name__ == "__main__":
    # Just change this number if it ever crashes again!
    resume_from_row = 70000 
    fast_upload("precomputed_vectors.csv", start_row=resume_from_row)