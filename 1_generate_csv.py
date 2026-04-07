import os
import csv
import time
import vertexai
from vertexai.language_models import TextEmbeddingModel
import numpy as np
from dotenv import load_dotenv

load_dotenv()

vertexai.init(project=os.getenv("PROJECT_ID"), location=os.getenv("REGION"))
model = TextEmbeddingModel.from_pretrained("text-embedding-004")

def generate_offline_data(input_file, output_file):
    # --- AUTO-RESUME LOGIC ---
    skip_rows = 0
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            skip_rows = sum(1 for row in f)
        print(f"> Found existing CSV with {skip_rows} rows. Resuming where we left off...")
    else:
        print(f"> Starting fresh offline vector generation...")

    # Open the output CSV file in append mode
    with open(output_file, 'a', newline='', encoding='utf-8') as out_f:
        writer = csv.writer(out_f)
        
        with open(input_file, 'r', encoding='utf-8') as in_f:
            reader = csv.reader(in_f, delimiter="\t")
            
            batch_size = 500
            current_batch = []
            total_processed = skip_rows # Start our counter at the resumed number
            current_file_row = 0

            for row in reader:
                # Always skip empty rows or headers
                if not row or row[0].startswith("!"):
                    continue
                
                # Skip rows we have already processed in a previous run
                if current_file_row < skip_rows:
                    current_file_row += 1
                    continue

                row = row + [""] * (15 - len(row))
                current_batch.append(row[:15])
                current_file_row += 1

                if len(current_batch) >= batch_size:
                    process_and_save_batch(writer, current_batch)
                    total_processed += len(current_batch)
                    print(f"Generated and saved {total_processed} vectors to CSV...")
                    current_batch = []
                    time.sleep(1) # Standard API pause
            
            # Catch the remaining rows at the end
            if current_batch:
                process_and_save_batch(writer, current_batch)
                total_processed += len(current_batch)
                print(f"Finished! Total vectors saved: {total_processed}")

def process_and_save_batch(writer, rows_data):
    texts = []
    for row in rows_data:
        text = f"Gene: {row[2]}. Function: {row[4]}. Category: {row[8]}. Qualifier: {row[3]}."
        texts.append(text)

    embeddings = []
    for i in range(0, len(texts), 50):
        sub_batch = texts[i:i+50]
        
        # --- EXPONENTIAL BACKOFF RETRY LOGIC ---
        max_retries = 5
        wait_time = 5
        
        for attempt in range(max_retries):
            try:
                emb = model.get_embeddings(sub_batch)
                embeddings.extend(emb)
                break # Success! Break out of the retry loop.
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"    [!] API blocked. Retrying in {wait_time}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(wait_time)
                    wait_time *= 2 # Double the wait time for the next attempt (5s -> 10s -> 20s)
                else:
                    print("    [X] Critical API Failure. Could not fetch batch.")
                    raise e # Crash so we don't save corrupted empty rows

        time.sleep(0.5)

    for i, emb in enumerate(embeddings):
        vector = np.array(emb.values)
        norm = np.linalg.norm(vector)
        if norm != 0:
            vector = vector / norm
        
        writer.writerow(rows_data[i] + [texts[i], vector.tolist()])

if __name__ == "__main__":
    generate_offline_data("ATH_GO_GOSLIM.txt", "precomputed_vectors.csv")