## How to Use
./start.sh

## LlamaIndex Pipeline Sample

This sample shows a small ingestion pipeline and a query script using LlamaIndex.

### Setup

1. Create and activate a virtualenv (optional).
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set your keys:
   ```bash
   cp .env.example .env
   # edit .env, set OPENAI_API_KEY and optional OPENAI_MODEL
   ```

### Ingest

Build the index from sample data and persist it locally:
```bash
python ingest.py
```

### Query

Load the persisted index and ask a question:
```bash
python query.py
# or override the question
QUESTION="このサンプル文書は何を含んでいる？" python query.py
```

### Files
- `data/sample.txt`: tiny sample corpus
- `ingest.py`: IngestionPipeline + transformations, persists storage under `.storage/default`
- `query.py`: Loads storage and runs a query
- `requirements.txt`: pinned deps
- `.env.example`: env template
