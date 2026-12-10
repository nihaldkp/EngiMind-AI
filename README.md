# EngiMind AI

**Your Intelligent Companion for Engineering Excellence.**

EngiMind AI is a Streamlit-based engineering education platform. It uses Google Gemini for tutoring, profile-scoped SQLite persistence, document extraction, and interactive study tools.

## Problem statement

Engineering students often need subject-specific explanations, numerical reasoning, structured revision material, code debugging, and exam practice. EngiMind AI provides these in a single coherent workspace.

## Objectives

- Explain engineering concepts at configurable difficulty levels.
- Solve numerical problems with explicit assumptions and steps.
- Generate notes, quizzes, and flashcards.
- Help explain and improve engineering code.
- Analyze uploaded PDF study material.
- Compare role-based, contextual, few-shot, structured, zero-shot, and constraint-based prompting.
- Keep separate local student profiles and learning histories on one device.
- Upload persistent PDF, DOCX, and TXT study materials and ask document-grounded questions.
- Track quiz performance, topic completion, goals, focused study time, XP, and achievements.

## Technologies

- Python 3.11+
- Streamlit
- Google Gemini API through the official `google-genai` Python SDK (only live provider)
- SQLite
- PyPDF
- Pandas, NumPy
- Plotly and Matplotlib
- Pytest

## Features

- AI Study Assistant with profile-scoped persistent chat history
- Student sign-in, profile switching, and local data isolation
- Persistent Study Materials library with grounded document questions
- My Progress dashboard with real activity analytics, goals, XP, and achievements
- Focused study timer for measured study-time tracking
- Numerical Problem Solver
- Smart Notes Generator
- AI Quiz Generator
- Flashcard Generator
- Programming Assistant
- PDF Study Material Analyzer
- Prompt Engineering Builder and comparison studio
- SQLite history, recent activity, progress, and profile-scoped document metadata

## Installation

```powershell
cd D:\Promptu
python -m pip install -r requirements.txt
```

## Environment configuration

Configure the project `.env` file with Gemini settings:

```text
AI_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-3.8-flash

AI_TIMEOUT_SECONDS=30
MAX_UPLOAD_MB=10
```

Gemini is the only supported provider. `AI_PROVIDER` must be `gemini` and a
valid `GEMINI_API_KEY` is required. AI actions always use Gemini; configuration
and service errors are displayed directly.
`AI_TIMEOUT_SECONDS` configures provider request timeouts. Never commit `.env`.

## Run

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit.

## Testing

```powershell
python -m pytest -q
```

Tests use mock providers and temporary SQLite databases; they do not consume API credits.

## Project structure

```text
app.py
config/
src/
  ai/
  prompt_engineering/
  features/
  database/
  utils/
data/
tests/
docs/
.streamlit/
```

## Limitations

- Live accuracy depends on the Gemini model and API availability.
- Numerical answers should be checked because language models can make calculation mistakes.
- Scanned PDFs require OCR, which is not included.
- Live quiz output is parsed and validated as structured JSON before presentation.
- Student profiles are local conveniences, not password-protected accounts; data remains on this device and is not cloud-synchronized.
- Study time is recorded only while the student-started focused timer is running; time spent reading or studying outside the timer is not inferred.

## Future enhancements

- OCR with a maintained OCR package
- User accounts
- Cloud database synchronization
- Worked-solution verification
- Export to PDF

## Screenshots

Add application screenshots to this section after running the Streamlit app.
