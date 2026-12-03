# Five CrewAI Projects API

This repository exposes the five CrewAI projects as a FastAPI backend. It uses the required request and response shape:

```json
{"input": "your text here"}
```

```json
{"output": "the generated result"}
```

## Projects and routes

| Route | Input | Result |
|---|---|---|
| `POST /agent1` | A blog topic | Web researched, edited Markdown blog post with source links |
| `POST /agent2` | One to three competitor URLs | Feature, pricing, news, and SWOT report |
| `POST /agent3` | Meeting transcript text | Five-line summary, action table, and decisions |
| `POST /agent4` | CSV text with `date,product,region,units_sold,unit_price,revenue` columns | Exact calculated sales report |
| `POST /agent5` | Support ticket text | Category, priority, assigned team, and response |

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
$env:GEMINI_API_KEY="your-gemini-api-key"  # Windows PowerShell
# export GEMINI_API_KEY="your-gemini-api-key"  # macOS/Linux
uvicorn app:app --reload
```

Set `GEMINI_MODEL` if your account uses a different CrewAI Gemini model name. The default matches the model in the supplied project code. API keys belong in environment variables or the hosting provider's secret settings; do not commit them.

Open `http://127.0.0.1:8000/docs` for interactive API documentation. The root `GET /` route is a health check. The five project routes are POST requests.

## Test in Postman

For each route, choose **POST**, use `http://127.0.0.1:8000/agentN`, and set **Body → raw → JSON**. A successful response has an `output` string. A working Gemini API key is required to generate outputs.

### Agent 1

```json
{"input":"AI applications in sustainable farming"}
```

### Agent 2

```json
{"input":"https://supabase.com, https://appwrite.io, https://convex.dev"}
```

### Agent 3

```json
{"input":"Meeting: Launch planning. Priya: Freeze features by May 15. Arjun: I will send QA sign-off by May 22. Neha: Final design assets are due May 18. Team decision: launch on June 15."}
```

### Agent 4

The JSON `input` value is the CSV content. Include the required header row:

```json
{"input":"date,product,region,units_sold,unit_price,revenue\n2026-05-01,Pro Plan,North America,18,49.0,882.0\n2026-05-02,Starter Plan,Europe,35,19.0,665.0"}
```

### Agent 5

```json
{"input":"I was charged twice for my subscription. Please help me get one charge refunded."}
```

## Deployment and submission

Deploy this backend with a Python hosting service, configure `GEMINI_API_KEY` in its environment settings, and start it with `uvicorn app:app --host 0.0.0.0 --port $PORT` (use the platform's required port variable). Test the deployed backend URL with the same POST requests before submitting. Submit the backend URL, not a frontend URL. This project folder contains only the requested `app.py`, `requirements.txt`, and `README.md` files.
