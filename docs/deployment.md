# Deployment

The app ships as one Docker image to [Render](https://render.com): a web service and a
managed PostgreSQL database, both declared in [`render.yaml`](../render.yaml). GitHub
Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) gates every deploy.

## 1. The pipeline

```mermaid
flowchart LR
  lint[lint<br/>ruff] --> types[typecheck<br/>mypy strict]
  types --> test[test<br/>SQLite, coverage ≥ 85%,<br/>demo data + cassettes reproduce]
  types --> pg[test-postgres<br/>full suite on postgres:17]
  test --> eval[eval-smoke<br/>10 sets, F1 = 1.0;<br/>results.json reproduces]
  test --> box[container<br/>build image, run on PostgreSQL,<br/>smoke test, SIGTERM]
  pg --> box
  eval --> deploy[deploy<br/>main only: Render deploy hook<br/>for this exact commit]
  box --> deploy
  deploy --> post[post-deploy<br/>wait for the commit on /healthz,<br/>smoke test the live URL]
```

| Job | What it proves |
|---|---|
| `lint`, `typecheck` | ruff format and lint clean; mypy strict on `src/`, `scripts/`, `migrations/`. |
| `test` | All tests on SQLite with the coverage gate. The committed demo PDFs and demo cassettes are byte-identical to what the seed regenerates. |
| `test-postgres` | The same suite on PostgreSQL 17: the real migrations, triggers (including the TRUNCATE block), LangGraph's Postgres checkpointer, and full runs. Each test gets its own database cloned from a migrated template ([`tests/pg_support.py`](../tests/pg_support.py)). |
| `eval-smoke` | The eval harness on 10 sets with the mocked LLM must score F1 = 1.0 with no failed runs. A full offline run must reproduce the committed `eval/results.json` exactly (timings excluded). README numbers can't drift from what the code produces. |
| `container` | The production image builds, runs as uid 10001, ships no tests, `.env` or uv, migrates an empty PostgreSQL on start, passes the smoke test, and shuts down cleanly on SIGTERM. |
| `deploy` | On pushes to `main` only, after every job above passes. It calls the Render deploy hook with `&ref=$GITHUB_SHA`, so exactly the tested commit ships. Render's auto-deploy is off, so nothing ships around the gate. |
| `post-deploy` | Waits until the live `/healthz` reports the new commit, then runs [`scripts/smoke_test.py`](../scripts/smoke_test.py) against the public URL. |

## 2. The smoke test

`scripts/smoke_test.py` checks a running deployment from the outside:

- health and readiness, with the database reachable and the schema at head;
- the page and its security headers (CSP without `unsafe-inline`, `nosniff`, frame denial, an HttpOnly reviewer cookie; over https also `Secure` and HSTS);
- the JSON API and its error shape, with no tracebacks or paths leaked;
- CORS refusing a foreign origin;
- one complete sample run streamed over SSE through the platform's proxy, with an intact audit chain.

The sample replays recorded responses, so the smoke test never spends model budget. It does use one of the visitor rate limit's runs.

```bash
uv run python scripts/smoke_test.py https://tally-recon.onrender.com
```

## 3. Container

- **Build stage:** uv installs the locked, non-dev dependencies, then the app as a regular package, into `/opt/venv`.
- **Runtime stage:** a clean `python:3.12-slim-bookworm` with only that venv, `alembic.ini`, `migrations/`, `data/demo/` and `data/demo_cache/`.
- `.dockerignore` is an allow-list, so nothing else can reach the image by accident.
- The image runs as `app` (uid 10001). Application files are owned by root and read-only to the app.
- [`docker/entrypoint.sh`](../docker/entrypoint.sh) runs `alembic upgrade head`, then `exec`s the server, so the app is PID 1 and receives SIGTERM.
- Render's free plan has no pre-deploy step, which is why migrations run here. On a paid plan, set `preDeployCommand: entrypoint migrate` and `MIGRATE_ON_START=false`.

## 4. Configuration on Render

| Variable | Source |
|---|---|
| `DATABASE_URL` | `fromDatabase.connectionString`, the internal URL. The app rewrites `postgresql://` to the `postgresql+psycopg://` async driver. |
| `PUBLIC_BASE_URL` | Unset. The app falls back to Render's `RENDER_EXTERNAL_URL`. Set it only for a custom domain. |
| `RENDER_GIT_COMMIT` | Injected by Render and reported by `/healthz`. The post-deploy job waits for it. |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `LLM_INPUT_PRICE_PER_MTOK_USD`, `LLM_OUTPUT_PRICE_PER_MTOK_USD` | `sync: false`. Typed into the Render Dashboard when the Blueprint is created, never stored in git. Prices come from the provider's current price page. `OPENAI_BASE_URL` is blank for OpenAI, or any OpenAI-compatible endpoint that supports strict `json_schema` output (see §5.1). |
| `DAILY_SPEND_CAP_USD`, `RUN_TOKEN_BUDGET`, `RATE_LIMIT_RUNS_PER_MINUTE` | Fixed in `render.yaml`: the public demo's hard limits. |
| `TRUSTED_PROXY_IPS` | `*`. The app is reachable only through Render's proxy, so its `X-Forwarded-For` gives the real client IP for rate limiting. |

`tests/unit/test_deploy_config.py` loads the app's real `Settings` from exactly the values `render.yaml` declares. A typo or invalid value there fails CI, not the deploy.

## 5. Free-plan trade-offs

Both resources use Render's free plans, so the demo costs nothing. From Render's documentation:

- The web service spins down after 15 idle minutes. The first visit after that takes about a minute.
- The database **expires 30 days after creation** unless upgraded. It has a 1 GB limit, no backups, and only one is allowed per workspace.
- The service's filesystem is ephemeral. The app keeps nothing there; all state is in PostgreSQL.

To keep the demo up past 30 days, change `plan` in `render.yaml` to a paid plan (see Render's current pricing), or recreate the database.

### 5.1 Running the model for free

The public demo can run on Groq's free plan, which serves `openai/gpt-oss-120b` through
an OpenAI-compatible API with strict structured outputs (constrained decoding). Set:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | a free key from console.groq.com |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` |
| `OPENAI_MODEL` | `openai/gpt-oss-120b` |
| `LLM_INPUT_PRICE_PER_MTOK_USD`, `LLM_OUTPUT_PRICE_PER_MTOK_USD` | `0` |

The free plan's request and token limits are low, and Groq's rate-limits page has the
current figures. A busy minute makes runs wait on the rate limit; once the daily quota
is spent, extractions fail as `LLM_RATE_LIMITED`, and items go to the reviewer with
facts only. Sample runs never call the model, so they keep working. Groq does not retain
inference inputs by default. To switch to OpenAI later, change these five values; no
code change is needed.

## 6. One-time setup

These steps are done by the repository owner, in their own accounts:

1. Push the repository to GitHub.
2. In Render: **New → Blueprint**, pick the repository, and enter the four `sync: false` values.
3. In Render, open the web service's **Settings → Deploy Hook** and copy the URL.
4. In GitHub, under **Settings → Secrets and variables → Actions**:
   - secret `RENDER_DEPLOY_HOOK_URL` = the hook;
   - variable `PUBLIC_BASE_URL` = the service URL, e.g. `https://tally-recon.onrender.com`.

Until step 4, the `deploy` and `post-deploy` jobs skip with a notice instead of failing.
