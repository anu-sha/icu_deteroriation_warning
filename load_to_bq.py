import json
import time
from google.cloud import bigquery, storage

PROJECT = "respiratory-support"
BUCKET = "respiratory-support-dataset"
GCS_PREFIX = "a-temporal-dataset-for-respiratory-support-in-critically-ill-patients-1.1.0"
DATASET = "icu_data"
TABLE = "patient_hours"
SCHEMA_FILE = "bq_schema.json"

with open(SCHEMA_FILE) as f:
    raw_schema = json.load(f)

schema = [
    bigquery.SchemaField(col["name"], col["type"])
    for col in raw_schema
]

bq_client = bigquery.Client(project=PROJECT)
gcs_client = storage.Client(project=PROJECT)

# Get all folder names from GCS
blobs = gcs_client.list_blobs(BUCKET, prefix=GCS_PREFIX + "/", delimiter="/")
list(blobs)  # must consume iterator to populate prefixes
folders = [p.rstrip("/").split("/")[-1] for p in blobs.prefixes]
print(f"Found {len(folders)} folders: {sorted(folders)[:5]} ...")

table_ref = f"{PROJECT}.{DATASET}.{TABLE}"

job_config = bigquery.LoadJobConfig(
    schema=schema,
    source_format=bigquery.SourceFormat.CSV,
    skip_leading_rows=1,
    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
)

BATCH_SIZE = 10  # max concurrent jobs per batch

def run_batch(batch):
    jobs = []
    for folder in batch:
        uri = f"gs://{BUCKET}/{GCS_PREFIX}/{folder}/*.csv"
        job = bq_client.load_table_from_uri(uri, table_ref, job_config=job_config)
        print(f"  Submitted {folder}: {job.job_id}")
        jobs.append((folder, job))
    failed = []
    for folder, job in jobs:
        try:
            job.result()
            print(f"  ✓ {folder}")
        except Exception as e:
            print(f"  ✗ {folder}: {e}")
            failed.append(folder)
    return failed

all_folders = sorted(folders)
all_failed = []

for i in range(0, len(all_folders), BATCH_SIZE):
    batch = all_folders[i:i + BATCH_SIZE]
    print(f"\nBatch {i // BATCH_SIZE + 1}: folders {batch[0]}–{batch[-1]}")
    failed = run_batch(batch)
    all_failed.extend(failed)
    if i + BATCH_SIZE < len(all_folders):
        print("Waiting 10s before next batch...")
        time.sleep(10)

print(f"\nDone. {len(all_folders) - len(all_failed)}/{len(all_folders)} folders loaded successfully.")
if all_failed:
    print(f"Failed folders: {all_failed}")
