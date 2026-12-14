# cloudai

A free, open-source AI CLI that runs entirely from the command line. Query Groq or Google Gemini, have multi-turn conversations, save named sessions, and pipe prompts from the shell — all with zero cost on the free tiers.

---

## Features

- **Two providers out of the box:** [Groq](https://console.groq.com/) and [Google Gemini](https://aistudio.google.com/)
- **One-shot mode:** pipe-friendly, scriptable queries
- **Interactive REPL:** named sessions with persistent history and system prompts
- **Config file:** set defaults once; override per call with flags
- **Streaming output** by default; `--no-stream` for spinner+full-response

---

## Install

```bash
# Clone and install in editable mode (development)
cd ~/Projects/cloudai
pip install -e .

# Or install from source directly
pip install .
```

**Requirements:** Python 3.10+

---

## API Keys

Both providers offer a free tier — no credit card required.

| Provider | Key env var       | Sign up |
|----------|-------------------|---------|
| Groq     | `GROQ_API_KEY`    | https://console.groq.com/ |
| Gemini   | `GEMINI_API_KEY`  | https://aistudio.google.com/app/apikey |

Add your keys to your shell profile:

```bash
export GROQ_API_KEY=gsk_...
export GEMINI_API_KEY=AIza...
```

---

## Quick Start

```bash
# One-shot query (uses defaults from config)
cloudai ask "What is the capital of France?"

# Pipe a prompt
echo "Summarise the CAP theorem in one sentence" | cloudai ask

# Switch provider or model on the fly
cloudai ask --provider gemini --model gemini-1.5-flash "Explain async/await"

# Start an interactive chat
cloudai chat

# Named session — resume where you left off
cloudai chat --session myproject
```

---

## Commands

### `cloudai ask [OPTIONS] [PROMPT]`

Send a one-shot prompt. Reads from stdin if `PROMPT` is omitted.

| Flag | Default | Description |
|------|---------|-------------|
| `--provider`, `-p` | config | AI provider (`groq` or `gemini`) |
| `--model`, `-m` | config | Model name |
| `--system`, `-s` | config | System prompt |
| `--no-stream` | off | Return full response instead of streaming |

```bash
cloudai ask "What is Rust?"
cloudai ask --provider gemini "Explain monads"
cloudai ask --no-stream --system "Reply in French" "Hello"
cat notes.txt | cloudai ask "Summarise this"
```

---

### `cloudai chat [OPTIONS]`

Start an interactive multi-turn chat session.

| Flag | Default | Description |
|------|---------|-------------|
| `--session`, `-n` | (anonymous) | Load or create a named session |
| `--provider`, `-p` | config | AI provider |
| `--model`, `-m` | config | Model name |
| `--system`, `-s` | config | System prompt |

```bash
cloudai chat
cloudai chat --session work
cloudai chat --session work --provider groq --model llama3-70b-8192
```

#### In-REPL commands

| Command | Description |
|---------|-------------|
| `/help` | Show all commands |
| `/exit` or `/quit` | End the session |
| `/clear` | Clear conversation history |
| `/system <text>` | Change the system prompt mid-session |
| `/save <name>` | Save current conversation as a named session |
| `/load <name>` | Load a saved session into the current context |
| `/list` | List all saved sessions |
| `/delete <name>` | Delete a saved session |

---

### `cloudai config show`

Print the current config file values.

```bash
cloudai config show
```

### `cloudai config set <key> <value>`

Set a config default.

| Key | Values | Description |
|-----|--------|-------------|
| `provider` | `groq`, `gemini` | Default provider |
| `model` | any model name | Default model |
| `system_prompt` | any string | Default system prompt |
| `stream` | `true`, `false` | Stream responses by default |

```bash
cloudai config set provider gemini
cloudai config set model gemini-1.5-flash
cloudai config set stream false
cloudai config set system_prompt "You are a concise assistant."
```

---

### `cloudai sessions list`

List all saved sessions.

```bash
cloudai sessions list
```

### `cloudai sessions delete <name>`

Delete a named session (prompts for confirmation unless `--yes`).

```bash
cloudai sessions delete old-session
cloudai sessions delete old-session --yes
```

---

## Config file

Stored at `~/.config/cloudai/config.yaml`. Created automatically on first run with these defaults:

```yaml
model: llama3-8b-8192
provider: groq
stream: true
system_prompt: ''
```

---

## Sessions

Conversation history is stored as JSON files at:

```
~/.local/share/cloudai/sessions/<name>.json
```

Each session includes provider, model, system prompt, and the full message history.

---

## Free-tier models

### Groq (fast inference)

| Model | Description |
|-------|-------------|
| `llama3-8b-8192` | Fast, default |
| `llama3-70b-8192` | More capable |
| `mixtral-8x7b-32768` | Long context |
| `gemma2-9b-it` | Google Gemma 2 |

See all models at https://console.groq.com/docs/models

### Gemini

| Model | Description |
|-------|-------------|
| `gemini-1.5-flash` | Fast, free tier |
| `gemini-1.5-pro` | More capable (limited free quota) |

See quotas at https://ai.google.dev/pricing

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run all tests
python -m pytest

# Run only unit tests (no API keys required)
python -m pytest tests/ -k "not live"
```

---

## Project structure

```
cloudai/
├── cli.py           # Click commands (ask, chat, config, sessions)
├── config.py        # Config file management
├── repl.py          # Interactive REPL loop
├── session.py       # Session persistence
└── providers/
    ├── base.py      # Abstract Provider interface
    ├── groq.py      # Groq (OpenAI-compatible)
    └── gemini.py    # Google Gemini
tests/
├── test_config.py
├── test_session.py
├── test_providers.py
├── test_cli.py
└── test_repl.py
```

---

## License

MIT
