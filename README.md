# llm-loop-helpers

Utility library for concurrent batch processing of DataFrames and lists, with built-in LLM structured-output helpers. Designed for workloads where every row in a DataFrame (or item in a list) needs to be sent through an expensive function — typically an LLM call — and you want concurrency, rate-limiting, progress bars, and error handling out of the box.

## Features

| Feature | Description |
|---|---|
| **`@batch_process` decorator** | Turn any single-row function into a concurrent DataFrame processor |
| **`batch_process_simple`** | Same idea, but for plain Python lists (no decorator needed) |
| **`getLLMJSON`** | Call an OpenAI-compatible LLM with Pydantic structured output, automatic fallback parsing via `json-repair`, and self-healing retries |
| **`BatchProcessorConfig`** | Global defaults for worker count and rate-limit delay |

---

## Installation

```bash
# Clone the repo
git clone <repo-url>
cd llm-loop-helpers

# Install dependencies
pip install -r requirements.txt
```

Or install as an editable package alongside your project:

```bash
pip install -e /path/to/llm-loop-helpers
```

### Dependencies

- `pandas >= 1.5`
- `numpy >= 1.23`
- `tqdm >= 4.64`
- `openai >= 1.0`
- `pydantic >= 2.0`
- `json-repair >= 0.25`

---

## Quick Start

### 1. `@batch_process` — DataFrame batch processing decorator

The decorator wraps a function that processes **one row** (as a `dict`) and makes it process an **entire DataFrame** concurrently.

```python
import pandas as pd
from llm_loop_helpers import batch_process, BatchProcessorConfig

# Optionally set global defaults
BatchProcessorConfig.set_default_workers(10)
BatchProcessorConfig.set_default_rate_limit(0.05)

@batch_process(max_workers=8, description="Sentiment Analysis")
def analyze_sentiment(row: dict, model=None) -> dict:
    text = row.get("text", "")
    result = model.predict(text)
    return {"sentiment": result.label, "score": result.score}

df = pd.DataFrame({"text": ["Hello world", "Great product!", "Terrible service"]})
results_df = analyze_sentiment(df, input_columns=["text"], model=my_model)
```

#### Decorator parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `max_workers` | `int \| None` | `BatchProcessorConfig` default (5) | Max concurrent threads |
| `rate_limit_delay` | `float \| None` | `BatchProcessorConfig` default (0.1) | Seconds to sleep before each call |
| `description` | `str` | `"Processing"` | Label shown in the progress bar |
| `error_handler` | `Callable \| None` | `None` | `(exception, index) -> default_value` |

#### Wrapper (call-time) parameters

When you call the decorated function, these extra arguments are available:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `df` | `pd.DataFrame` | *(required)* | Input DataFrame |
| `input_columns` | `list[str] \| None` | `None` | Columns to pass to the function. `None` = entire row |
| `output_columns` | `list[str] \| None` | `None` | Expected output columns. `None` = infer from first result |
| `workers` | `int \| None` | `None` | Override `max_workers` for this call only |
| `delay` | `float \| None` | `None` | Override `rate_limit_delay` for this call only |
| `show_progress` | `bool` | `True` | Show/hide `tqdm` progress bar |
| `**kwargs` | | | Forwarded to your processing function |

---

### 2. `batch_process_simple` — list batch processing

For when your data is a plain list rather than a DataFrame.

```python
from llm_loop_helpers import batch_process_simple

def fetch_data(url):
    import requests
    return requests.get(url).json()

urls = ["http://api.example.com/1", "http://api.example.com/2"]
results = batch_process_simple(
    func=fetch_data,
    items=urls,
    max_workers=20,
    rate_limit_delay=0.1,
    description="Fetching API data",
    error_default=None,
)
```

Returns a list in the **same order** as the input.

---

### 3. `getLLMJSON` — structured LLM output with fallback parsing

Calls an OpenAI-compatible API using **structured outputs** (Pydantic model as `response_format`). If structured parsing fails, it falls back to:

1. `json-repair` on the raw response
2. Regex extraction of the first `{…}` block
3. Asking the LLM to fix its own broken JSON

```python
from openai import OpenAI
from pydantic import BaseModel
from llm_loop_helpers import getLLMJSON

class Sentiment(BaseModel):
    label: str
    score: float

client = OpenAI(base_url="http://localhost:11434/v1", api_key="dummy")

messages = [
    {"role": "system", "content": "Classify sentiment."},
    {"role": "user", "content": "I love this product!"},
]

result = getLLMJSON(messages, client, "qwen3:32b-q4_K_M", Sentiment)
# result == {"label": "positive", "score": 0.98}
```

---

## Real-World Example: Thyroid Report Extraction

Below is a condensed version of how this library is used in [`reports_processing.py`](../reports_processing.py) to extract structured data from ultrasound thyroid reports using a local LLM.

```python
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel
from string import Template
from llm_loop_helpers import getLLMJSON, batch_process

# ── LLM setup ────────────────────────────────────────────────────────────────
llm_client = OpenAI(base_url="http://192.168.1.204:11434/v1", api_key="dummy")
model_name = "qwen3:32b-q4_K_M"

# ── Pydantic schema for structured output ─────────────────────────────────────
class NoduleCharacteristics(BaseModel):
    composition: int | None
    echogenicity: int | None
    shape: int | None
    margin: int | None
    echogenic_foci: list[int] | None

class Nodule(BaseModel):
    location: str | None
    size_cm: list[float] | None
    characteristics: NoduleCharacteristics | None
    tr: int | None

class ThyroidReportExtraction(BaseModel):
    isthmus_size_cm: float | None
    right_lobe_size_cm: list[float] | None
    left_lobe_size_cm: list[float] | None
    nodules: list[Nodule] | None

# ── System prompt ─────────────────────────────────────────────────────────────
sys_msg = {
    "role": "developer",
    "content": (
        "You are a helpful medical assistant. You will be provided with "
        "ultrasound thyroid reports. Your task is to accurately extract "
        "specific measurements and characteristics of the thyroid gland "
        "and any nodules present, formatting the output in strict JSON."
    ),
}

# ── Prompt template (shortened for clarity) ───────────────────────────────────
prompt_template = Template(
    "Extract thyroid nodule data from this report as JSON:\n${report_text}"
)

# ── Single-row processing function ───────────────────────────────────────────
def process_report(row):
    prompt = prompt_template.substitute(report_text=row["Report text"])
    messages = [sys_msg, {"role": "user", "content": prompt}]
    return getLLMJSON(messages, llm_client, model_name, ThyroidReportExtraction)

# ── Decorate to enable batch processing ──────────────────────────────────────
@batch_process(max_workers=8)
def process_row(row):
    return process_report(row)

# ── Run ───────────────────────────────────────────────────────────────────────
df_thy = pd.read_csv("US Thy Aug-Dec 2025.csv", sep=";")

# Process a few rows for testing
results = process_row(df_thy.iloc[10:15])
print(results.to_string())

# Process the full dataset
results = process_row(df_thy)
results.to_csv("thyroid_reports_extracted.csv", index=False)
```

### What happens under the hood

1. `process_row(df)` is called with the full DataFrame.
2. The `@batch_process` decorator spins up a `ThreadPoolExecutor` with 8 workers.
3. Each row is converted to a `dict` and passed to `process_report()`.
4. `getLLMJSON()` calls the local Ollama server using structured output (Pydantic schema).
5. Results are collected with a `tqdm` progress bar and merged back into the DataFrame.

---

## API Reference

### `getLLMJSON(message_lst, client, model_name, response_format, **kwargs)`

| Parameter | Type | Description |
|---|---|---|
| `message_lst` | `list[dict]` | Chat messages (`role` / `content` dicts) |
| `client` | `OpenAI` | An `openai.OpenAI` client instance |
| `model_name` | `str` | Model identifier (e.g. `"gpt-4o"`, `"qwen3:32b-q4_K_M"`) |
| `response_format` | `type[BaseModel]` | Pydantic model class for structured output |
| `**kwargs` | | Forwarded to the OpenAI completions call |

**Returns:** `dict` — the parsed JSON response.

---

### `@batch_process(...)`

Decorator. See [parameters table above](#decorator-parameters).

The decorated function signature should be:

```python
def my_func(row: dict, **kwargs) -> dict:
    ...
```

Where `row` is a single DataFrame row as a dictionary, and the return value is a dict whose keys become new DataFrame columns.

---

### `batch_process_simple(func, items, ...)`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `func` | `Callable` | *(required)* | Function to apply to each item |
| `items` | `list` | *(required)* | Items to process |
| `max_workers` | `int \| None` | Config default | Concurrent threads |
| `rate_limit_delay` | `float \| None` | Config default | Delay between calls |
| `description` | `str` | `"Processing"` | Progress bar label |
| `error_default` | `Any` | `None` | Value returned on error |
| `show_progress` | `bool` | `True` | Show progress bar |

**Returns:** `list` — results in the same order as input.

---

### `BatchProcessorConfig`

Class methods for global defaults:

```python
BatchProcessorConfig.set_default_workers(10)      # default: 5
BatchProcessorConfig.set_default_rate_limit(0.05)  # default: 0.1 seconds
```

---

## Advanced Patterns

### Override workers per call

```python
@batch_process(max_workers=5)
def process(row):
    return {"done": True}

result1 = process(df1)               # uses 5 workers
result2 = process(df2, workers=20)   # uses 20 workers for this call only
```

### Custom error handling

```python
def on_error(exception, index):
    return {"error": str(exception), "index": index}

@batch_process(max_workers=10, error_handler=on_error)
def risky_process(row):
    if row.get("bad_data"):
        raise ValueError("Bad data")
    return {"result": "ok"}
```

### Passing extra arguments

Any `**kwargs` you pass at call time are forwarded to your function:

```python
@batch_process(max_workers=8)
def translate(row, target_lang="es"):
    return {"translated": do_translate(row["text"], target_lang)}

results = translate(df, target_lang="fr")
```

---

## License

MIT
