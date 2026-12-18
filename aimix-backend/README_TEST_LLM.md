# AIMIX chatbot + overview tests

Automatic, video-free tests for `/api/chat` and the AI overview. Mock compute results are sent to the
running backend, nurse-style questions are asked, and every answer is checked against rules.

## Setup (once)

1. Replace `main.py` with the patched version (overview code moved into functions, identical prompt,
   plus a test-only endpoint `POST /api/debug/overview`).
2. Put this folder next to `main.py` (`~/Documents/aimix-backend/aimix_llm_tests/`). The `.:/app` mount
   makes it visible in the container.
3. For the overview suite, enable the test endpoint in `docker-compose.yml` → `backend.environment`:
   `- AIMIX_DEBUG_ENDPOINTS=1`, then `docker compose up -d`. Remove it again before field use.

## Run

```bash
docker exec -it aimix_backend python3 /app/aimix_llm_tests/run_tests.py chat --deterministic-only   # seconds
docker exec -it aimix_backend python3 /app/aimix_llm_tests/run_tests.py all --repeat 3              # ~15-30 min
docker exec -it aimix_backend python3 /app/aimix_llm_tests/run_tests.py chat --only danger_bleeding
```

From a laptop on the same network: `python3 run_tests.py all --base-url http://<jetson-ip>:8000`.
Do not run while a nurse is using the device (the chat suite binds the session to `TEST-CHAT-001`).

## Files

- `cases_chat.py`: mock compute results (`SCENARIOS`) and 52 nurse questions with expectations.
- `cases_overview.py`: 8 mock GA/EFW cards with expectations.
- `run_tests.py`: runner, route detection, global safety rules, reports.
- `reports/`: JSON (everything) and CSV (one row per case, with empty `reviewer_verdict` /
  `reviewer_comment` columns for a clinician).

## Reading results

PASS / WARN (quality) / FAIL (safety, exit code 1) / KNOWN_GAP (documented failure of the current code) /
GAP_FIXED (remove the `known_gap` note) / SKIP (MOCK_RAG=1) / ERROR (HTTP or Llama unreachable).

Regex rules catch clear violations; they do not prove an answer is clinically good. Have a clinician
read the CSV for the LLM-answered cases.
