# Deploying for free

The goal is a public demo link for the README and your resume. Everything below uses free tiers: **Render** (API + UI), **MongoDB Atlas M0** (database with Vector Search), **Upstash** (Redis), and an **Anthropic** or **Gemini** API key.

Free tiers change. Check each provider's current limits before you rely on them.

## 1. MongoDB Atlas (M0)

1. Create a free M0 cluster at https://cloud.mongodb.com.
2. Database Access: add a user with a strong password.
3. Network Access: allow `0.0.0.0/0` (Render's free plan has no fixed outbound IP).
4. Connect → Drivers → copy the `mongodb+srv://...` string. This is `MONGO_URI`.

The app creates the vector and full-text search indexes itself on startup. M0 allows a small number of search indexes per cluster; this app needs two.

## 2. Upstash Redis

1. Create a free Redis database at https://upstash.com.
2. Copy the `rediss://...` URL (TLS). This is `REDIS_URL`.

## 3. Load the regulations into Atlas (from your PC)

Ingest locally against the cloud database, so the small Render instance never has to load the embedding model for 600+ pages:

```powershell
# in the repo folder, with uv installed
$env:MONGO_URI = "mongodb+srv://..."      # Atlas
$env:REDIS_URL = "rediss://..."           # Upstash
uv run python -m scripts.download_sources
uv run python -m scripts.ingest_sources --inline
```

Check in the Atlas UI that `autosafety.chunks` has documents and that both search indexes show **READY**.

## 4. Render

1. Push the repo to GitHub (already done).
2. Render dashboard → **New → Blueprint** → pick this repo. Render reads `render.yaml` and proposes two services: `autosafety-api` and `autosafety-ui`.
3. Fill in the secrets it asks for:
   - `autosafety-api`: `MONGO_URI`, `REDIS_URL`, `ANTHROPIC_API_KEY`
   - `autosafety-ui`: `API_URL` = the API's public URL, for example `https://autosafety-api.onrender.com`
4. Deploy. Open `https://<api>/health`; it should report both dependencies as up.
5. Open the UI URL and ask a question.

To use Gemini instead, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` on the API service.

### Free plan caveats

- **Sleep:** free web services sleep after a period of no traffic, and the first request after that takes a while. Open the demo a minute before an interview.
- **Memory:** the free instance has 512 MB. The API loads the BGE-small embedding model (about 130 MB) to embed questions, which fits, but uploading large PDFs through the hosted UI can run out of memory. Ingest from your PC (step 3) instead.
- **No background worker** on the free plan, which is why `render.yaml` sets `INGESTION_MODE=background`.

## 5. Record the demo GIF

1. Open the UI, ask two questions, one regulation lookup ("What does UN R155 require for a CSMS?") and one follow-up ("And how is it different in R156?"). Expand the citations.
2. Record about 60 seconds with ScreenToGif (Windows, free) or ShareX.
3. Save it as `docs/demo.gif`, then in the README replace the Demo line with:

```markdown
**Live demo:** https://<your-ui>.onrender.com

![Demo](docs/demo.gif)
```

## 6. Fill in the Results table

With the stack running and a real API key:

```powershell
uv run python -m scripts.benchmark_cache              # cold vs cached latency
uv run python -m evals.run_evals --url http://localhost:8000   # full eval with judge
```

Copy the numbers from the console and `evals/results/latest.md` into the README's Results table. Or run the **Evals** workflow from the GitHub Actions tab after adding `ANTHROPIC_API_KEY` as a repository secret (Settings → Secrets and variables → Actions).
