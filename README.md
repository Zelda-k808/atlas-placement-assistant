# Atlas SkillTech Placement & Internship Cell Assistant

A local assistant for Atlas SkillTech University that answers a student’s question from the placement policy documents, or from a live student, drive, application, or ticket record. It can also register for a drive, withdraw from a drive, or open a helpdesk ticket when the student explicitly asks it to.

Policy text stays in `docs/`. Live records and actions stay in `tools_stub.py`. The language model chooses a tool and writes the reply. Python checks the numbers, blocks invented IDs, and builds the `source` field. Changing a policy file takes effect on the next question. Nothing in the model weights has to be retrained.

The default local model is **Ollama `qwen3:8b`**, which fits a MacBook Air with 16 GB of memory. If that model is not installed, the client uses `qwen2.5:7b`. If Ollama is not running, it uses `OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, or `GROQ_API_KEY`.

## What a question can do

| Kind of question | Where the answer comes from |
| --- | --- |
| Eligibility, CTC tiers, CRP, internships, PPOs, resume rules, dress code, support hours, withdrawal rules | The 14 policy files in `docs/`, retrieved with BM25 |
| “Am I eligible?”, drive status, application status, ticket status | `tools_stub.py` |
| “Register me”, “Withdraw me”, “Raise a ticket” | The same tools, and only when the wording is a command |
| A fact that is not in the documents or the tools | `source: "none"`, status `unanswerable` |
| A personal request with no student ID, company, or ticket details | `source: "none"`, status `ambiguous`, plus a short clarifying question |

## How it is built

Retrieval alone cannot read a live CGPA or register someone for a drive. Putting the policy numbers into a fine-tune is the wrong place for them: those numbers change, and a small local model will still invent a nearby figure. The optional LoRA in `finetune/` teaches only routing and wording. It is not the system of record.

1. **`rag.py`** indexes every `.txt` file in `docs/` with BM25, filename boosting, and a small synonym list (`ctc`, `crp`, `ppo`, `cgpa`, and similar). Search and full-document read are tools, so a pure status question is not forced to cite a policy file.
2. **`agent.py`** runs a tool loop. It refuses a mutating call on a question such as “Can I register?”, refuses a student ID or company the user did not type, and attaches deterministic comparisons (tier from fixed CTC, one-offer rule, withdrawal inside 48 hours) read from the policy files.
3. **`llm_client.py`** sends the tool schemas to Ollama’s tool API and also accepts a `<tool_call>` block if the model prints one. Thinking mode is off so the loop stays short.
4. **`_format_source`** writes `document: …`, `tool: …`, or `none` from what actually ran. A filename the model mentions but never retrieved is dropped.

## Results on the 17 labelled questions

`python evaluate.py` against `qna - qna.csv` with `qwen3:8b` (`eval_report.json`):

| Check | Result |
| --- | --- |
| BM25 Recall@3 | 0.900 |
| Source exact match | 1.000 (17/17) |
| Source component F1 | 1.000 |
| Trick and ambiguity control | 1.000 |
| Average judge score | 4.647 / 5 |
| Average token F1 | 0.341 |

Recall@3 misses one mixed question, “P3004 here - can I register for NimbusSoft?”, until `check_eligibility` shows the CRP shortfall and the agent reads `career_readiness_program.txt`. Token F1 stays modest because the reference answers are one sentence and the assistant repeats the figures and conditions from the source. The earlier `qwen2.5:7b` run is kept in the same report history: source exact match was 0.882 and the judge score was 4.471. `eval_qwen3_8b.json` is the Qwen3 run saved on its own.

`python test_logic.py` checks retrieval ranking, invented-tier scrubbing, and source formatting without loading a model.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull qwen3:8b
```

**Web UI.** Double-click `Start Assistant.command`, or run:

```bash
./start.sh
```

That script creates the virtual environment if it is missing, starts Ollama when it is installed, pulls `qwen3:8b` the first time, and opens http://127.0.0.1:8000. The page has sample questions, the JSON reply, a reset for in-memory registrations and tickets, and the policy text beside the chat.

`Start Placement Assistant.command` is the earlier launcher. It starts `webapp.py` on http://127.0.0.1:8765 and uses the same page.

**Command line** (the batch format is a list of questions in, and a list of `{query, answer, source, confidence_or_reasoning}` out):

```bash
.venv/bin/python run.py --queries sample_queries.json --out sample_results.json
.venv/bin/python evaluate.py
.venv/bin/python test_logic.py
```

`stress_queries.json` / `stress_results.json` cover the fixed-versus-total CTC case (BrightPay), a withdrawal inside 48 hours (Orbit Labs), a CGPA failure (P3006), a missing ID, and a fee the documents do not mention.

## Optional behavior LoRA

```bash
python finetune/train.py
```

This expects `mlx-lm` in `~/mlx-env`. It builds a small JSONL set with `finetune/build_dataset.py` and runs a 4-bit LoRA on `mlx-community/Qwen2.5-3B-Instruct-4bit` (rank-style defaults in the script: 4 layers, batch size 1, 120 steps, gradient checkpointing). Loss is masked to the assistant’s own turn, so tool outputs are context rather than facts to memorize. The adapter is written to `adapters/placement-behavior/`, which is gitignored because it is a local training artifact. Serving stays on Ollama `qwen3:8b` unless `LLM_PROVIDER=mlx` is set and that adapter exists.

## Layout

| Path | Role |
| --- | --- |
| `agent.py` | Tool loop, guards, numeric checks, source string |
| `rag.py` | BM25 index over `docs/` |
| `llm_client.py` | Ollama, MLX adapter, and API fallbacks |
| `tools_stub.py` | In-memory students, drives, applications, and tickets |
| `docs/` | The 14 placement policy files |
| `run.py` | Batch CLI |
| `server.py` | Web UI on port 8000, used by `start.sh` |
| `webapp.py` | Earlier web UI on port 8765 |
| `web/index.html` | Chat page used by both servers |
| `start.sh`, `Start Assistant.command` | One-click launch of Ollama plus `server.py` |
| `Start Placement Assistant.command` | One-click launch of `webapp.py` |
| `evaluate.py`, `test_logic.py` | Scored run and offline checks |
| `qna - qna.csv` | Labelled questions, expected answers, and expected sources |
| `sample_queries.json`, `sample_results.json` | CLI sample input and the generated output |
| `stress_queries.json`, `stress_results.json` | Extra edge cases and their output |
| `eval_report.json`, `eval_qwen3_8b.json` | Saved evaluation numbers |
| `finetune/` | Dataset builder and the short MLX LoRA script |
| `starter_run.py` | Minimal CLI shape the batch runner follows |
| `requirements.txt` | `requests` and `rank-bm25` |

## Limits

- `run.py` answers each question on its own. A clarifying question does not continue in a second turn unless you use the web UI and ask again.
- BM25 matches words and the synonym list. A paraphrase with none of those words depends on the model choosing a filename from the document index.
- Registrations, withdrawals, and new tickets live in memory for the current process. The web UI **Reset** reloads `tools_stub.py`. A later question in the same batch sees the earlier action.
- An 8B model on a 16 GB Mac takes several seconds for a question that needs more than one tool call.
