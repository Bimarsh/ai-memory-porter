# ai-memory-porter

Export ChatGPT conversation history into a portable, vendor-neutral **AI Memory Pack**.

## What This Tool Solves (Demo)

Imagine you have months of ChatGPT usage and want to move to another model or run a local LLM. Right now, your history is trapped in a vendor export. `ai-memory-porter` turns that raw history into a clean, vendor-neutral **AI Memory Pack** that can travel across systems.

### Example Flow

1) Export your ChatGPT data (ZIP)
2) Convert to a portable memory pack
3) Reuse the memory in Claude, Gemini, or a local LLM

```bash
# 1) Import ChatGPT export
ai-memory-porter import chatgpt_export.zip

# 2) Summarize into memory units
ai-memory-porter summarize

# 3) Export formats for any platform
ai-memory-porter export --format=md,json,prompt,embeddings
```

### Outputs You Get

- `memory.md`: human-readable summary you can review and edit
- `memory.json`: structured, vendor-neutral memory schema
- `system_prompt.txt`: prompt block you can paste into any LLM
- `embeddings.json`: vectors for a local vector DB

### Where It Helps

- Switching AI providers without losing context or preferences
- Bootstrapping a local LLM with real user memory
- Centralizing long-term projects, goals, and preferences across tools
- Building memory-aware apps without vendor lock-in

## Step-by-Step Walkthrough

### 1) Export ChatGPT Data
- Go to ChatGPT Settings → Data Controls → Export Data.
- Download the ZIP file and note the path (for example, `~/Downloads/chatgpt_export.zip`).

### 2) Import the Export

```bash
ai-memory-porter import ~/Downloads/chatgpt_export.zip
```

This extracts and normalizes all conversations into `.ai-memory-porter/conversations.json`.

Sample `conversations.json` snippet (what the ZIP contains):

```json
[
  {
    "id": "conversation-1",
    "title": "Build a CLI tool",
    "create_time": 1704067200,
    "mapping": {
      "1": {
        "message": {
          "id": "msg-1",
          "author": {"role": "user"},
          "content": {"parts": ["I am a software engineer working on ai-memory-porter."]}
        }
      }
    }
  }
]
```

### 3) Summarize Into Memory Packs

```bash
ai-memory-porter summarize
```

This deduplicates repeated content, groups conversations by topic, and builds a structured memory pack at `.ai-memory-porter/memory_pack.json`.

### 4) Export For Reuse

```bash
ai-memory-porter export --format=md,json,prompt,embeddings --output-dir=./memory-output
```

Generated files:
- `memory-output/memory.md`
- `memory-output/memory.json`
- `memory-output/system_prompt.txt`
- `memory-output/embeddings.json`

Example CLI output:

```text
Imported 2 conversations into .ai-memory-porter/conversations.json
Summarized 2 conversations into 2 groups
Exported formats: md, json, prompt, embeddings to memory-output
```

### 5) Use the Memory Pack

- Paste `system_prompt.txt` into any LLM system prompt area.
- Load `memory.json` into your own tooling or app.
- Ingest `embeddings.json` into your vector database.

## Features
- Import ChatGPT export ZIP or `conversations.json`
- Deduplicate repetitive content
- Group conversations by topic using embeddings or heuristics
- Extract personal facts, projects, and communication style preferences
- Generate `memory.md`, `memory.json`, `system_prompt.txt`, `embeddings.json`
- Pluggable embedding backends and AI provider sync targets

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
# Optional embeddings backend
pip install -e ".[embeddings]"
```

## Usage

```bash
ai-memory-porter import chatgpt_export.zip
ai-memory-porter summarize
ai-memory-porter export --format=md,json,prompt,embeddings
ai-memory-porter sync --target=claude
```

## Output Files
- `memory.md` - human readable summary
- `memory.json` - structured schema
- `system_prompt.txt` - prompt block for any LLM
- `embeddings.json` - embeddings for vector DB ingestion

## Architecture
- `ai_memory_porter.models` defines the vendor-neutral memory schema and payloads.
- `ai_memory_porter.embedding` provides a pluggable embedding interface with a default local backend.
- `ai_memory_porter.processing` handles deduplication, grouping, and summarization.
- `ai_memory_porter.exporters` renders each output format.
- `ai_memory_porter.plugins` registers embedding backends and sync providers.

## Example
See `examples/` for sample outputs.

## Notes
- No cloud dependencies by default.
- The `sync` command is a scaffold to wire in new providers.
