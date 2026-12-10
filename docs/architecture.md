# Architecture

## Main components

- `app.py`: Streamlit sign-in, profile switching, navigation, interface, and session state.
- `config/`: subjects and environment settings.
- `src/ai/`: Gemini provider, common AI engine, and reusable prompts.
- `src/prompt_engineering/`: prompt builders and prompting techniques.
- `src/features/`: domain logic for study, materials, progress analytics, rewards, numerical, notes, quiz, flashcards, code, and PDFs.
- `src/database/`: backward-compatible SQLite migrations, local student profiles, profile-scoped history, materials, and rewards.
- `src/utils/`: validation and formatting.

## Request flow

1. Streamlit captures and validates input.
2. A feature module builds a specialized prompt.
3. `AIEngine` requires `AI_PROVIDER=gemini` and a configured `GEMINI_API_KEY`.
4. `SQLiteGeminiRequestLimiter` reserves one of four application-wide request slots
   per rolling 60-second window before each outbound Gemini attempt. SQLite
   `BEGIN IMMEDIATE` serializes reservations across sessions and processes that
   use the same database file. Upstream `Retry-After` rate limits are stored as
   a shared cooldown.
5. The Gemini provider performs a timed live request, retries only eligible
   transient failures, and reports sanitized service errors. Explicit rate
   limits and quota failures are never automatically retried.
6. The UI prevents repeated identical submissions for 15 seconds per Streamlit
   session and displays a countdown when the local or upstream request limit
   blocks a request.

The SQLite limit is shared only by processes using the same database file on a
filesystem with reliable SQLite locking. It is not a distributed limiter for
separate database copies or multiple hosts.

## Student data

The app requires a local student profile before opening learning pages. Profiles
are convenience labels, not secure authentication. Learning history, goals,
quiz attempts, topic completion, XP, achievements, and Study Materials metadata
are scoped by the selected profile. Uploaded document files are stored in a
local per-profile folder; SQLite preserves their extracted text and metadata.
Focused study duration is recorded only through the explicit start/finish timer.
