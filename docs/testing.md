# Testing methodology

Automated tests cover:

- Prompt generation and formatting
- Input and PDF validation
- Database initialization, insertion, reading, and deletion
- Student-profile normalization, isolation, and persistence after database reopen
- Profile-scoped Study Materials persistence
- Idempotent XP awards and achievement persistence
- Progress calculations, focused study-time charts, and goal tracking
- Quiz scoring
- Flashcard generation
- Gemini request and response behavior with mocked responses
- Gemini-only configuration, missing-key, and live API error handling
- Four-per-minute SQLite request limiting, retry cooldowns, duplicate submission
  suppression, and countdown calculations
- Cross-process SQLite reservation concurrency using a temporary database
- PDF extraction error classes

Run:

```powershell
python -m pytest -q
```

Tests use temporary SQLite databases and mocked Gemini responses. They do not
make live Gemini requests or consume API credits.
