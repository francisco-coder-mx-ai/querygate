# QueryGate

**Intelligent Query Routing for LLM Cost Optimization**

QueryGate uses NLP analysis to determine whether a query should be handled locally or sent to an LLM, reducing API costs by up to 70% for common queries.

## The Problem

Sending every query to an LLM is expensive. Many queries (calculations, unit conversions, date/time, etc.) can be handled faster and cheaper with local handlers.

## The Solution

QueryGate analyzes queries using NLP to:
- **Detect Intent**: Identify what the user wants (calculate, convert, spell check, etc.)
- **Score Complexity**: Determine if local handling is sufficient
- **Route Intelligently**: Send to local handlers or LLM based on confidence

## Features

- **8 Local Handlers**: Calculator, Unit Converter, Date/Time, Spell Check, Sentiment, Language Detection, Text Utils, Text Extraction
- **NLP-Based Routing**: Pattern matching + intent detection
- **Transparent Scoring**: Every routing decision is explainable
- **Web Interface**: Beautiful UI for testing queries
- **REST API**: Easy integration with any application
- **Configurable Threshold**: Tune routing sensitivity

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
python app.py

# Open http://localhost:5000
```

## API Usage

```python
import requests

response = requests.post('http://localhost:5000/api/route', json={
    'query': "What's 15% tip on $67.50?"
})

result = response.json()
# {
#     "decision": "local",
#     "handler": "Calculator",
#     "result": "The tip is $10.13",
#     "score": -88,
#     "saved_llm_call": true
# }
```

## Handlers

| Handler | Handles | Example |
|---------|---------|---------|
| Calculator | Math expressions, percentages, tips | "What's 20% of 150?" |
| Unit Converter | Length, weight, temperature, currency | "Convert 5 miles to km" |
| Date/Time | Current time, date calculations | "What day is March 15?" |
| Spell Check | Spelling corrections | "How do you spell recieve?" |
| Sentiment | Emotion analysis | "Is this text positive?" |
| Language Detection | Identify languages | "What language is 'Bonjour'?" |
| Text Utils | Word count, character count | "Count words in this text" |
| Text Extractor | Extract emails, URLs, numbers | "Find all emails in this text" |

## Routing Logic

Queries are scored on a scale from -100 (definitely local) to +100 (definitely LLM):

- **Negative scores**: Route to local handler
- **Zero threshold**: Default routing decision point
- **Positive scores**: Route to LLM

Score factors:
- Intent match strength
- Pattern recognition confidence
- Entity extraction success
- Query complexity

## Installation

```bash
git clone https://gitlab.com/akercito/querygate.git
cd querygate
pip install -r requirements.txt
python app.py
```

## Testing

```bash
pytest tests/ -v
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        QueryGate                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Query ──► NLP Engine ──► Router ──┬──► Local Handler       │
│                                    │                         │
│                                    └──► LLM Handler          │
│                                                              │
│  NLP Engine:                                                 │
│  ├── Intent Detection                                        │
│  ├── Entity Extraction                                       │
│  ├── Pattern Matching                                        │
│  └── Complexity Scoring                                      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## License

MIT
