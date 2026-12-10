import streamlit as st
import io
import math
import mimetypes
import time
from datetime import date, datetime
from pathlib import Path
import plotly.express as px

from config.settings import AI_PROVIDER, DATABASE_PATH, GEMINI_MODEL, MAX_UPLOAD_MB
from config.subjects import SUBJECTS, DIFFICULTY_LEVELS, EXPLANATION_STYLES
from src.ai.ai_engine import AIEngine
from src.ai.request_limiter import (
    GeminiRequestLimitError,
    SQLiteGeminiRequestLimiter,
    claim_duplicate_request,
    countdown_seconds,
    request_fingerprint,
)
from src.database.db import Database
from src.database.history import HistoryStore
from src.features.study_assistant import generate_study_answer
from src.features.numerical_solver import generate_numerical_solution
from src.features.notes_generator import generate_notes
from src.features.quiz_generator import generate_quiz, calculate_score
from src.features.flashcards import generate_flashcards
from src.features.code_assistant import generate_code_help
from src.features.document_analyzer import extract_pdf_text, DocumentExtractionError
from src.prompt_engineering.prompt_builder import build_prompt
from src.prompt_engineering.zero_shot import zero_shot_prompt
from src.prompt_engineering.few_shot import few_shot_prompt
from src.ai.prompt_templates import document_prompt
from src.utils.validators import validate_pdf, validate_text
from src.features.study_materials import (
    MAX_FILE_SIZE_MB,
    answer_grounded_question,
    grounded_answer_prompt,
    process_uploaded_document,
    remove_document,
    selected_material_context,
)
from src.features.learning_rewards import reward_completed_activity
from src.features.progress_tracker import (
    calculate_goal_progress,
    get_completed_topics,
    get_daily_activity,
    get_daily_study_time,
    get_goals,
    get_learning_summary,
    get_quiz_trend,
    get_revision_suggestions,
    get_study_time_distribution,
    get_subject_progress,
)

st.set_page_config(
    page_title="EngiMind AI",
    page_icon=":material/psychology:",
    layout="wide",
)


@st.fragment(run_every="1s")
def _render_gemini_countdown():
    deadline = st.session_state.get("gemini_wait_until")
    if deadline is None:
        return
    remaining = countdown_seconds(deadline)
    if remaining <= 0:
        st.session_state.pop("gemini_wait_until", None)
        st.session_state.pop("gemini_wait_message", None)
        return
    message = st.session_state.get(
        "gemini_wait_message",
        "Gemini requests are temporarily paused.",
    )
    st.warning(f"{message} Try again in {remaining} seconds.")


def _show_gemini_wait(message: str, wait_seconds: float) -> None:
    if wait_seconds <= 0:
        st.error(message)
        return
    deadline = time.time() + wait_seconds
    if deadline > st.session_state.get("gemini_wait_until", 0):
        st.session_state.gemini_wait_until = deadline
        st.session_state.gemini_wait_message = message
    _render_gemini_countdown()


def _show_ai_error(error: Exception) -> None:
    if isinstance(error, GeminiRequestLimitError) and error.wait_seconds > 0:
        _show_gemini_wait(str(error), error.wait_seconds)
    else:
        st.error(str(error))


def _is_duplicate_submission(action_key: str, request_data: object) -> bool:
    wait = claim_duplicate_request(
        st.session_state._recent_ai_requests,
        action_key,
        request_fingerprint(request_data),
        time.monotonic(),
        15.0,
    )
    if wait is None:
        return False
    _show_gemini_wait(
        "This same request was just submitted. To avoid a duplicate, please wait.",
        wait,
    )
    return True


def _ai_action_clicked(action_key: str, request_data: object, label: str, **kwargs) -> bool:
    if not st.button(label, **kwargs):
        return False
    return not _is_duplicate_submission(action_key, request_data)


@st.cache_resource
def _get_gemini_request_limiter(database_path: str) -> SQLiteGeminiRequestLimiter:
    return SQLiteGeminiRequestLimiter(database_path)


base_database = Database(DATABASE_PATH)

pending_profile_action = st.session_state.pop("pending_profile_action", None)
if pending_profile_action is not None:
    for key in list(st.session_state.keys()):
        if not key.startswith("$$"):
            del st.session_state[key]
    if pending_profile_action:
        st.session_state.active_student_id = pending_profile_action

profiles = base_database.list_student_profiles()
profile_by_id = {profile["id"]: profile for profile in profiles}
active_student_id = st.session_state.get("active_student_id")
if active_student_id not in profile_by_id:
    active_student_id = None

if active_student_id is None:
    with st.container(border=True):
        st.caption("ENGIMIND AI · ENGINEERING LEARNING")
        st.title(
            "Make progress, one concept at a time.",
            icon=":material/school:",
        )
        st.write(
            "Choose your local student profile or create one to continue learning."
        )
    with st.container(border=True):
        st.subheader("Student sign in")
        st.caption(
            "Enter your name to continue. Profiles and learning history are stored on this device; "
            "this is a local profile feature, not secure account authentication."
        )
        if profiles:
            sign_in_mode = st.segmented_control(
                "Continue or create a profile",
                options=["Continue with a profile", "Create a new profile"],
                default="Continue with a profile",
                key="sign_in_mode",
            )
        else:
            sign_in_mode = "Create a new profile"
        with st.form("student_sign_in"):
            if sign_in_mode == "Continue with a profile":
                selected_profile_id = st.selectbox(
                    "Student profile",
                    options=[profile["id"] for profile in profiles],
                    format_func=lambda value: profile_by_id[value]["name"],
                    key="sign_in_profile",
                )
                student_name = ""
            else:
                selected_profile_id = ""
                student_name = st.text_input(
                    "Your name",
                    max_chars=80,
                    placeholder="e.g. Avery Chen",
                    key="new_profile_name",
                )
            submitted = st.form_submit_button(
                "Continue",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
            )
        if submitted:
            if selected_profile_id:
                st.session_state.pending_profile_action = selected_profile_id
                st.rerun()
            elif student_name.strip():
                try:
                    profile = base_database.create_student_profile(student_name)
                    st.session_state.pending_profile_action = profile["id"]
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            else:
                st.error("Enter your name to create a student profile.")
    st.stop()

active_profile = profile_by_id[active_student_id]
database = base_database.for_student(active_student_id)
history_store = HistoryStore(database)
request_limiter = _get_gemini_request_limiter(str(DATABASE_PATH))
engine = AIEngine(request_limiter=request_limiter)
STUDY_MATERIALS_ROOT = Path(__file__).resolve().parent / "data" / "study_materials"
STUDY_MATERIALS_DIR = STUDY_MATERIALS_ROOT / active_student_id

for state_key, default_value in (
    ("activity", []),
    ("quiz_answers", {}),
    ("flashcard_index", 0),
    ("show_flashcard_answer", False),
    ("study_material_selection", []),
    ("activity_started_at", {}),
    ("_recent_ai_requests", {}),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value
if st.session_state.get("gemini_wait_until") is not None:
    _render_gemini_countdown()
if "chat" not in st.session_state:
    st.session_state.chat = history_store.get_chat()
if "flashcards" not in st.session_state:
    saved_flashcards = history_store.get_latest_flashcard_set()
    st.session_state.flashcards = saved_flashcards["cards"]
    st.session_state.flashcard_topic = saved_flashcards["topic"]

def _material_from_record(record: dict) -> dict:
    metadata = record["metadata"]
    return {
        "id": record["material_id"],
        "name": record["filename"],
        "type": Path(record["filename"]).suffix.lstrip(".").upper(),
        "sha256": metadata.get("sha256", record["material_id"]),
        "size": record["file_size"],
        "text": record["extracted_text"],
        "status": metadata.get("status", "Ready"),
        "stored_name": metadata.get("stored_name", ""),
    }

def _adopt_legacy_materials() -> list[str]:
    if st.session_state.get("legacy_materials_checked"):
        return []
    st.session_state.legacy_materials_checked = True
    warnings = []
    if not STUDY_MATERIALS_ROOT.exists():
        return warnings
    STUDY_MATERIALS_DIR.mkdir(parents=True, exist_ok=True)
    existing = st.session_state.study_materials
    for legacy_path in STUDY_MATERIALS_ROOT.iterdir():
        if not legacy_path.is_file() or legacy_path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
            continue
        try:
            content = legacy_path.read_bytes()
            uploaded = io.BytesIO(content)
            uploaded.name = legacy_path.name
            result = process_uploaded_document(uploaded, STUDY_MATERIALS_DIR, existing)
            if result["duplicate"]:
                continue
            document = result["document"]
            stored = database.upsert_study_material(
                document["id"],
                document["name"],
                mimetypes.guess_type(document["name"])[0] or "application/octet-stream",
                document["size"],
                document["text"],
                {
                    "sha256": document["sha256"],
                    "stored_name": document["stored_name"],
                    "status": document["status"],
                    "migrated_from_previous_library": True,
                },
            )
            existing.append(_material_from_record(stored))
        except DocumentExtractionError as exc:
            warnings.append(f"{legacy_path.name}: {exc}")
        except (OSError, ValueError) as exc:
            warnings.append(
                f"{legacy_path.name}: Could not read or import this local file "
                f"({type(exc).__name__})."
            )
    return warnings

if "study_materials" not in st.session_state:
    st.session_state.study_materials = [
        _material_from_record(record) for record in database.list_study_materials()
    ]

if active_profile == profiles[0]:
    legacy_warnings = _adopt_legacy_materials()
    if legacy_warnings:
        st.session_state.legacy_material_warnings = legacy_warnings

def mode_badge():
    if engine.provider_configured:
        st.caption(":material/cloud_done: Gemini configured for live requests")
    else:
        st.error(
            "Gemini API key is missing. Add GEMINI_API_KEY to .env; "
            "AI requests cannot be completed.",
            icon=":material/key_off:",
        )

def page_header(title: str, description: str, icon: str = ":material/school:"):
    with st.container(border=True):
        title_col, status_col = st.columns([4, 1], vertical_alignment="center")
        with title_col:
            st.markdown(f"### {icon} {title}")
            st.caption(description)
        with status_col:
            mode_badge()

def render_output(title: str, text: str, icon: str = ":material/auto_awesome:"):
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.markdown(text)

def choose_subject(label: str, key: str) -> str:
    selected = st.selectbox(label, SUBJECTS + ["Other"], key=key)
    if selected == "Other":
        return st.text_input(
            "Enter a subject",
            placeholder="e.g. Biomedical Engineering",
            key=f"{key}_custom",
        ).strip()
    return selected

def record_activity(label: str, description: str):
    history_store.log_activity(label, description)
    st.session_state.activity.insert(0, {"activity_type": label, "description": description})

def record_completed_activity(activity_type: str, subject: str, topic: str,
                             minutes: int = 0, metadata: str = "",
                             reward_key: str = "", score: int = 0, total: int = 0):
    activity_id = history_store.record_learning_activity(
        activity_type, subject, topic, minutes, metadata
    )
    _award_activity_reward(
        reward_key or f"activity:{activity_id}",
        activity_type,
        f"Completed {activity_type.replace('_', ' ')}",
        score,
        total,
    )
    return activity_id

def _award_activity_reward(
    event_key: str,
    activity_type: str,
    description: str,
    score: int = 0,
    total: int = 0,
):
    result = reward_completed_activity(
        history_store,
        database,
        event_key,
        activity_type,
        description,
        score,
        total,
    )
    if result["xp_awarded"]:
        st.toast(f"+{result['xp_awarded']} XP · {description}", icon=":material/bolt:")
    for achievement in result["new_achievements"]:
        st.toast(
            f"Achievement unlocked: {achievement['name']}",
            icon=":material/emoji_events:",
        )

def record_measured_session(activity_key: str, activity_type: str, subject: str,
                            topic: str, minimum_seconds: int = 1):
    started = st.session_state.activity_started_at.pop(activity_key, None)
    if started is None:
        return
    elapsed = max(minimum_seconds, math.ceil(time.monotonic() - started))
    activity_id = history_store.record_learning_activity(
        activity_type, subject, topic, elapsed // 60, str(elapsed)
    )
    _award_activity_reward(
        f"activity:{activity_id}",
        activity_type,
        f"Completed {activity_type.replace('_', ' ')}",
    )

def selected_study_context(query: str = "", max_chars: int = 12000) -> str:
    return selected_material_context(
        st.session_state.study_materials,
        st.session_state.get("study_material_selection", []),
        query,
        max_chars,
    )

def page_home():
    page_header(
        f"Welcome back, {active_profile['name']}",
        "Your personal workspace for engineering study, practice, and progress.",
        ":material/school:",
    )

    left, right = st.columns([2, 1])
    with left:
        st.markdown(
            """
            ### Engineering understanding, one step at a time
            Learn difficult concepts, solve numerical problems, generate notes,
            practise quizzes, and test yourself with AI-assisted engineering tools.
            """
        )
    with right:
        with st.container(border=True):
            st.metric("Experience points", history_store.get_xp_total())
            st.caption("Earned through completed learning activities")

    st.subheader("Quick access")
    cards = [
        ("Study Assistant", "Ask structured engineering questions", ":material/smart_toy:", study),
        ("Study Materials", "Upload and ground answers in PDFs, DOCX, and TXT", ":material/library_books:", study_materials),
        ("Numerical Solver", "Solve problems with explicit steps", ":material/calculate:", numerical),
        ("Notes Generator", "Create exam-ready study notes", ":material/description:", notes),
        ("Quiz Generator", "Practise with adaptive questions", ":material/quiz:", quiz),
        ("Flashcards", "Review definitions and formulas", ":material/style:", flashcards),
        ("Code Assistant", "Explain, debug, and improve code", ":material/code:", code),
        ("PDF Analysis", "Review and question course documents", ":material/picture_as_pdf:", pdf),
        ("Prompt Studio", "Build and compare engineering prompts", ":material/tune:", prompt),
        ("My Progress", "Review recorded learning activity", ":material/monitoring:", my_progress),
    ]
    with st.grid(3):
        for title, description, icon, page in cards:
            with st.container(border=True):
                st.markdown(f"#### {icon} {title}")
                st.write(description)
                st.page_link(page, label=f"Open {title}", icon=icon)

    st.subheader("Recent activity")
    activity = history_store.get_activity(6)
    if not activity:
        st.info("No recent activity yet. Start by asking the Study Assistant.", icon=":material/history:")
        st.markdown("**Getting started**")
        st.caption(
            "1. Ask a question in Study Assistant. 2. Add course files in Study Materials. "
            "3. Practise with a quiz or flashcards."
        )
    else:
        for item in activity:
            st.write(f"**{item['activity_type']}** — {item['description']}")

    st.subheader("Your learning progress")
    progress = get_learning_summary(database)
    goal_frame = get_goals(database)
    completed_frame = get_completed_topics(database)
    progress_cols = st.columns(4)
    progress_cols[0].metric("This week", f"{get_daily_activity(database, 7)['activity'].sum()} activities")
    recent_quiz = get_quiz_trend(database)
    latest_score = (
        f"{recent_quiz.iloc[-1]['accuracy']:.1f}%"
        if not recent_quiz.empty else "No quiz yet"
    )
    progress_cols[1].metric("Latest quiz", latest_score)
    progress_cols[2].metric("Study streak", f"{progress['current_streak']} day(s)")
    progress_cols[3].metric("Topics completed", progress["topics_completed"])
    detail_cols = st.columns(4)
    detail_cols[0].metric("Total study time", f"{progress['study_minutes'] / 60:.1f} hrs")
    detail_cols[1].metric("Quizzes completed", progress["quizzes_attempted"])
    detail_cols[2].metric("Average quiz score", f"{progress['average_quiz_score']:.1f}%")
    detail_cols[3].metric("Experience points", history_store.get_xp_total())

    weekly_activity = get_daily_activity(database, 7)
    if weekly_activity["activity"].sum():
        activity_chart = px.line(
            weekly_activity,
            x="date",
            y="activity",
            markers=True,
            title="Weekly learning activity",
        )
        activity_chart.update_layout(
            template="plotly_dark",
            xaxis_title="Day",
            yaxis_title="Recorded activities",
            margin=dict(l=8, r=8, t=40, b=8),
        )
        st.plotly_chart(
            activity_chart,
            width="stretch",
            alt="Daily completed learning activities over the last seven days",
        )
    else:
        st.caption("Your weekly activity chart will appear after your first completed learning activity.")

    if not completed_frame.empty:
        latest = completed_frame.iloc[0]
        st.caption(f"Recently completed: {latest['subject']} — {latest['topic']}")
    current_goals = (
        goal_frame.drop_duplicates(subset=["goal_type", "subject"])
        if not goal_frame.empty
        else goal_frame
    )
    if current_goals.empty:
        st.caption("No goals set yet. Set daily or weekly goals in My Progress.")
    else:
        for goal in current_goals[
            current_goals["goal_type"].isin(["daily_minutes", "weekly_minutes"])
        ].head(2).to_dict("records"):
            current, target = calculate_goal_progress(database, goal)
            unit = "minutes"
            goal_label = "Daily study goal" if goal["goal_type"] == "daily_minutes" else "Weekly study goal"
            st.progress(
                min(1.0, current / target),
                text=f"{goal_label} · {goal['subject']}: {current}/{target} {unit}",
            )
    st.page_link(
        my_progress,
        label="Open My Progress",
        icon=":material/monitoring:",
    )
    achievements = history_store.get_achievements()
    st.subheader("Achievements")
    if achievements:
        st.write(
            " · ".join(
                f":material/emoji_events: {item['name']}"
                for item in achievements[-5:]
            )
        )
    else:
        st.caption("Achievements unlock as you complete genuine learning activities.")
    st.subheader("Recently uploaded materials")
    materials = st.session_state.get("study_materials", [])
    if not materials:
        st.caption("Documents uploaded to this student profile will appear here.")
        st.page_link(
            study_materials,
            label="Open Study Materials",
            icon=":material/library_books:",
        )
    else:
        for material in materials[:3]:
            st.caption(
                f":material/description: {material['name']} · "
                f"{material['type']} · {material['status']}"
            )

def page_study():
    page_header(
        "Study Assistant",
        "Ask engineering questions and receive structured explanations.",
        ":material/chat:",
    )

    subject = choose_subject("Engineering subject", "study_subject")
    difficulty = st.segmented_control("Difficulty", DIFFICULTY_LEVELS, key="study_difficulty")
    style = st.selectbox("Explanation style", EXPLANATION_STYLES, key="study_style")
    selected_count = len(st.session_state.get("study_material_selection", []))
    if selected_count:
        st.caption(f":material/library_books: {selected_count} selected study material(s) will be used as context.")

    if st.button("Clear conversation", icon=":material/delete_sweep:", key="clear_chat"):
        st.session_state.chat = []
        history_store.clear_chat()

    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask an engineering question", submit_mode="disable")
    if prompt and not _is_duplicate_submission(
        "study_chat",
        (
            subject,
            difficulty,
            style,
            prompt,
            tuple(st.session_state.get("study_material_selection", [])),
        ),
    ):
        st.session_state.activity_started_at["study"] = time.monotonic()
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.status("Preparing engineering explanation", state="running") as status:
                try:
                    result = generate_study_answer(
                        engine, subject or "Engineering", difficulty or "Intermediate",
                        style, prompt, st.session_state.chat[:-1],
                        selected_study_context(prompt),
                    )
                    status.update(label="Explanation ready", state="complete")
                    render_output("Explanation", result["text"])
                    st.session_state.chat.append({"role": "assistant", "content": result["text"]})
                    history_store.add_chat(subject or "Engineering", "user", prompt)
                    history_store.add_chat(subject or "Engineering", "assistant", result["text"])
                    record_activity("Study Assistant", f"Answered a question in {subject or 'Engineering'}")
                    if result["mode"] == "live":
                        record_measured_session(
                            "study",
                            "study_question",
                            subject or "Engineering",
                            prompt[:80],
                        )
                except Exception as exc:
                    status.update(label="Unable to generate answer", state="error")
                    _show_ai_error(exc)
def page_numerical():
    page_header(
        "Numerical Solver",
        "Enter the known values and target quantity to work through an engineering problem.",
        ":material/calculate:",
    )
    subject = choose_subject("Subject", "numerical_subject")
    problem = st.text_area(
        "Engineering problem",
        height=180,
        placeholder="Example: A 10 Ω resistor carries a 2 A current. Find the voltage across the resistor.",
        key="numerical_problem",
    )
    if _ai_action_clicked(
        "numerical_solver",
        (subject, problem),
        "Solve step by step",
        icon=":material/calculate:",
        type="primary",
        key="solve_problem",
    ):
        try:
            st.session_state.activity_started_at["numerical"] = time.monotonic()
            result = generate_numerical_solution(engine, subject, problem)
            render_output("Worked solution", result["text"])
            if result["mode"] == "live":
                record_measured_session(
                    "numerical", "numerical_solver", subject, problem[:80]
                )
            st.download_button(
                "Download solution",
                result["text"],
                file_name="engimind_solution.txt",
                mime="text/plain",
                icon=":material/download:",
                key="download_solution",
            )
            record_activity("Numerical Solver", f"Generated a solution for {subject}")
        except Exception as exc:
            _show_ai_error(exc)

def page_notes():
    page_header(
        "Notes Generator",
        "Create structured revision notes from a topic, source text, or PDF.",
        ":material/description:",
    )
    subject = choose_subject("Subject", "notes_subject")
    detail = st.segmented_control("Detail level", ["Short notes", "Detailed notes"], key="notes_detail")
    topic = st.text_area("Topic or paste study material", height=180, key="notes_topic")
    uploaded = st.file_uploader(
        "Or upload a PDF",
        type=["pdf"],
        key="notes_pdf",
        max_upload_size=MAX_UPLOAD_MB,
    )

    if _ai_action_clicked(
        "generate_notes",
        (subject, detail, topic, uploaded.name if uploaded else None),
        "Generate notes",
        icon=":material/description:",
        type="primary",
        key="generate_notes",
    ):
        try:
            st.session_state.activity_started_at["notes"] = time.monotonic()
            source = topic
            if uploaded is not None:
                validate_pdf(uploaded)
                source = extract_pdf_text(uploaded)
                if len(source) > 12000:
                    source = source[:12000]
            result = generate_notes(
                engine,
                subject,
                source,
                detail or "Detailed notes",
                selected_study_context(source),
            )
            render_output("Generated notes", result["text"])
            history_store.save_note(topic[:80] or uploaded.name, subject, result["text"])
            record_activity("Notes Generator", f"Created notes for {subject}")
            st.download_button(
                "Download notes",
                result["text"],
                file_name="engimind_notes.txt",
                mime="text/plain",
                icon=":material/download:",
                key="download_notes",
            )
            if result["mode"] == "live":
                record_measured_session(
                    "notes", "notes_generated", subject, topic[:80] or "Uploaded PDF"
                )
        except (DocumentExtractionError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            _show_ai_error(exc)

def page_quiz():
    page_header(
        "Quiz Generator",
        "Create a practice quiz, submit your answers, and review the explanations.",
        ":material/quiz:",
    )
    col1, col2 = st.columns(2)
    with col1:
        subject = choose_subject("Subject", "quiz_subject")
        topic = st.text_input("Topic", key="quiz_topic", placeholder="e.g. Fourier transform")
    with col2:
        question_type = st.selectbox(
            "Question type",
            ["Multiple-choice questions", "True or false", "Short-answer questions", "Conceptual questions", "Numerical questions"],
            key="quiz_type",
        )
        difficulty = st.segmented_control("Difficulty", ["Beginner", "Intermediate", "Advanced"], key="quiz_difficulty")
        count = st.slider("Number of questions", 1, 10, 3, key="quiz_count")

    if _ai_action_clicked(
        "generate_quiz",
        (subject, topic, question_type, difficulty, count),
        "Generate quiz",
        icon=":material/quiz:",
        type="primary",
        key="generate_quiz",
    ):
        st.session_state.pop("generated_quiz", None)
        st.session_state.quiz_submitted = False
        try:
            st.session_state.activity_started_at["quiz"] = time.monotonic()
            result = generate_quiz(
                engine,
                subject,
                topic,
                question_type,
                difficulty or "Intermediate",
                count,
                selected_study_context(topic),
            )
            st.session_state.generated_quiz = result["questions"]
            st.session_state.quiz_submitted = False
            st.session_state.quiz_attempt_saved = False
            record_activity("Quiz Generator", f"Generated a quiz on {topic}")
            if result["mode"] == "live":
                record_completed_activity(
                    "quiz_generated", subject, topic
                )
        except Exception as exc:
            _show_ai_error(exc)

    if st.session_state.get("generated_quiz"):
        with st.form("quiz_attempt"):
            for index, question in enumerate(st.session_state.generated_quiz):
                label = f"{index + 1}. {question['question']}"
                if question["options"]:
                    options = [
                        f"{key}. {value}" for key, value in question["options"].items()
                    ]
                    st.radio(label, options, index=None, key=f"quiz_answer_{index}")
                else:
                    st.text_input(label, key=f"quiz_answer_{index}")
            submitted = st.form_submit_button(
                "Submit quiz", icon=":material/send:", type="primary"
            )
        if submitted:
            st.session_state.quiz_submitted = True
            st.session_state.quiz_submitted_answers = {
                str(index): st.session_state.get(f"quiz_answer_{index}", "")
                for index in range(len(st.session_state.generated_quiz))
            }
        if st.session_state.get("quiz_submitted"):
            questions = st.session_state.generated_quiz
            answers = st.session_state.quiz_submitted_answers
            objective_answers = {
                str(index): question["answer"]
                for index, question in enumerate(questions)
                if question["objective"]
            }
            submitted_answers = {
                key: value for key, value in answers.items() if key in objective_answers
            }
            score, total = calculate_score(submitted_answers, objective_answers)
            if total:
                st.success(f"Auto-graded score: {score}/{total}")
            else:
                st.info("This quiz has no objective questions to auto-grade.")
            subjective_count = sum(not question["objective"] for question in questions)
            if subjective_count:
                st.info(
                    f"{subjective_count} open-ended response(s) need self-review; "
                    "they are not automatically graded."
                )
            for index, question in enumerate(questions):
                st.markdown(f"**Answer {index + 1}:** {question['answer']}")
                if question["explanation"]:
                    st.caption(question["explanation"])
            if total and not st.session_state.get("quiz_attempt_saved", False):
                attempt_id = history_store.save_quiz_attempt(
                    subject, topic, score, total
                )
                st.session_state.quiz_attempt_saved = True
                record_completed_activity(
                    "quiz_attempt",
                    subject,
                    topic,
                    0,
                    f"{score}/{total}",
                    reward_key=f"quiz:{attempt_id}",
                    score=score,
                    total=total,
                )

def page_flashcards():
    page_header(
        "Flashcards",
        "Create and review question-and-answer cards for an engineering topic.",
        ":material/style:",
    )
    topic = st.text_input("Topic", key="flashcard_topic", placeholder="e.g. Fourier series")
    if _ai_action_clicked(
        "generate_flashcards",
        (
            topic,
            tuple(st.session_state.get("study_material_selection", [])),
        ),
        "Generate flashcards",
        icon=":material/style:",
        key="generate_flashcards",
    ):
        try:
            st.session_state.activity_started_at["flashcards"] = time.monotonic()
            result = generate_flashcards(
                engine,
                topic,
                selected_study_context(topic),
            )
            st.session_state.flashcard_topic = topic
            st.session_state.flashcards = result["cards"]
            st.session_state.flashcard_index = 0
            st.session_state.show_flashcard_answer = False
            history_store.save_flashcards(topic, st.session_state.flashcards)
            record_activity("Flashcards", f"Created flashcards for {topic}")
            if result["mode"] == "live":
                record_completed_activity("flashcards_generated", "General", topic)
        except Exception as exc:
            _show_ai_error(exc)

    cards = st.session_state.get("flashcards", [])
    if not cards:
        st.info("Enter a topic and generate flashcards to begin.", icon=":material/info:")
        return
    index = st.session_state.flashcard_index
    card = cards[index]
    st.progress((index + 1) / len(cards), text=f"Card {index + 1} of {len(cards)}")
    with st.container(border=True):
        st.markdown(f"### {card['question']}")
        if st.session_state.show_flashcard_answer:
            st.markdown(f"**Answer:** {card['answer']}")
        if st.button("Reveal answer", icon=":material/visibility:", key="reveal_card"):
            st.session_state.show_flashcard_answer = True
            st.rerun()

    previous, revision, understood, next_card = st.columns(4)
    with previous:
        if st.button("Previous", icon=":material/arrow_back:", key="previous_card"):
            st.session_state.flashcard_index = max(0, index - 1)
            st.session_state.show_flashcard_answer = False
            st.rerun()
    with revision:
        if st.button("Needs revision", icon=":material/replay:", key="needs_revision"):
            card_id = history_store.update_flashcard_status(
                st.session_state.flashcard_topic, card["question"], "needs_revision"
            )
            if card_id is not None:
                record_completed_activity(
                    "flashcard_review",
                    "General",
                    st.session_state.flashcard_topic,
                    0,
                    "needs_revision",
                    reward_key=f"flashcard-review:{card_id}",
                )
            st.success("Marked for revision")
    with understood:
        if st.button("Understood", icon=":material/check_circle:", key="understood_card"):
            card_id = history_store.update_flashcard_status(
                st.session_state.flashcard_topic, card["question"], "understood"
            )
            if card_id is not None:
                record_completed_activity(
                    "flashcard_review",
                    "General",
                    st.session_state.flashcard_topic,
                    0,
                    "understood",
                    reward_key=f"flashcard-review:{card_id}",
                )
            st.success("Marked as understood")
    with next_card:
        if st.button("Next", icon=":material/arrow_forward:", key="next_card"):
            st.session_state.flashcard_index = min(len(cards) - 1, index + 1)
            st.session_state.show_flashcard_answer = False
            st.rerun()

def page_code():
    page_header(
        "Code Assistant",
        "Get help explaining, debugging, generating, or improving engineering code.",
        ":material/code:",
    )
    language = st.segmented_control("Language", ["Python", "MATLAB", "C", "C++"], key="code_language")
    task = st.selectbox(
        "Task",
        ["Explain code", "Debug errors", "Generate beginner-friendly code", "Explain line by line", "Suggest improvements"],
        key="code_task",
    )
    code = st.text_area("Code or error description", height=220, key="code_input")
    if _ai_action_clicked(
        "analyze_code",
        (language, task, code),
        "Analyze code",
        icon=":material/code:",
        type="primary",
        key="analyze_code",
    ):
        try:
            st.session_state.activity_started_at["code"] = time.monotonic()
            result = generate_code_help(engine, language or "Python", task, code)
            render_output("Code guidance", result["text"])
            record_activity("Code Assistant", f"Analyzed {language or 'Python'} code")
            if result["mode"] == "live":
                record_measured_session(
                    "code", "code_assistant", language or "Programming", task
                )
        except Exception as exc:
            _show_ai_error(exc)

def page_pdf():
    page_header(
        "PDF Analysis",
        "Extract selectable PDF text, review it, and analyze it or your selected library materials.",
        ":material/picture_as_pdf:",
    )
    uploaded = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        key="pdf_upload",
        max_upload_size=MAX_UPLOAD_MB,
    )
    if uploaded is not None:
        try:
            validate_pdf(uploaded)
            text = extract_pdf_text(uploaded)
            st.success(f"Extracted {len(text):,} characters from {uploaded.name}")
            with st.expander("Extracted text preview", expanded=False):
                st.text_area("Document text", text[:5000], height=250, key="pdf_preview")

            task = st.segmented_control(
                "Analysis task",
                ["Summarize", "Identify important topics", "Generate questions", "Answer a grounded question"],
                key="pdf_task",
            )
            question = ""
            if task == "Answer a grounded question":
                question = st.text_input("Question", key="pdf_question")
            if _ai_action_clicked(
                "analyze_pdf",
                (uploaded.name, text, task, question),
                "Analyze document",
                icon=":material/document_scanner:",
                type="primary",
                key="analyze_pdf",
            ):
                if task == "Answer a grounded question":
                    question = validate_text(question, "PDF question", 3, 5000)
                prompt = document_prompt(text, task or "Summarize", question)
                result = engine.generate(prompt, "document")
                render_output("Document analysis", result["text"])
                record_activity("PDF Analyzer", f"Analyzed {uploaded.name}")
                if result["mode"] == "live":
                    record_completed_activity(
                        "pdf_analysis",
                        "General",
                        task or "PDF document",
                        0,
                        uploaded.name,
                    )
        except (DocumentExtractionError, ValueError, RuntimeError) as exc:
            _show_ai_error(exc)
    else:
        st.divider()
        st.subheader("Analyze Study Materials")
        if not st.session_state.study_materials:
            st.info("Upload study materials in the Study Materials page to use this context.")
        else:
            material_names = {
                item["id"]: item["name"] for item in st.session_state.study_materials
            }
            selected = st.multiselect(
                "Study materials",
                options=list(material_names),
                format_func=lambda document_id: material_names[document_id],
                default=st.session_state.get("study_material_selection", []),
                key="pdf_context_selection",
            )
            st.session_state.study_material_selection = selected
            task = st.segmented_control(
                "Analysis task",
                ["Summarize", "Identify important topics", "Generate questions", "Answer a grounded question"],
                key="pdf_context_task",
            )
            question = ""
            if task == "Answer a grounded question":
                question = st.text_input("Question", key="pdf_context_question")
            if _ai_action_clicked(
                "analyze_selected_materials",
                (tuple(selected), task, question),
                "Analyze selected materials",
                icon=":material/document_scanner:",
                key="analyze_context",
            ):
                context = selected_study_context(question or str(task))
                if not context:
                    st.error("Select at least one document with extracted text.")
                else:
                    try:
                        if task == "Answer a grounded question":
                            question = validate_text(question, "PDF question", 3, 5000)
                            prompt = grounded_answer_prompt(question, context)
                        else:
                            prompt = document_prompt(context, task or "Summarize", question)
                        result = engine.generate(prompt, "document")
                        render_output("Study materials analysis", result["text"])
                        record_activity("PDF Analyzer", "Analyzed selected Study Materials")
                        if result["mode"] == "live":
                            record_completed_activity(
                                "pdf_analysis",
                                "General",
                                task or "Study Materials",
                                0,
                            )
                    except (ValueError, RuntimeError) as exc:
                        _show_ai_error(exc)

def page_study_materials():
    page_header(
        "Study Materials",
        "Keep a private local library for this student profile and ground AI-assisted study in its text.",
        ":material/library_books:",
    )
    for warning in st.session_state.get("legacy_material_warnings", []):
        st.warning(f"Previous document not imported: {warning}")

    with st.container(border=True):
        st.markdown("**Add course materials**")
        st.caption(
            "PDF, DOCX, or TXT · Up to 10 MB per file · Files, extracted text, and metadata "
            "are stored locally for this student profile and persist across sessions."
        )
    uploads = st.file_uploader(
        "Upload study materials",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        max_upload_size=MAX_FILE_SIZE_MB,
        key="study_material_uploads",
    )

    if uploads:
        for uploaded in uploads:
            try:
                result = process_uploaded_document(
                    uploaded,
                    STUDY_MATERIALS_DIR,
                    st.session_state.study_materials,
                )
                if result["duplicate"]:
                    st.info(f"Already uploaded: {result['document']['name']}")
                else:
                    document = result["document"]
                    stored = database.upsert_study_material(
                        document["id"],
                        document["name"],
                        mimetypes.guess_type(document["name"])[0]
                        or "application/octet-stream",
                        document["size"],
                        document["text"],
                        {
                            "sha256": document["sha256"],
                            "stored_name": document["stored_name"],
                            "status": document["status"],
                        },
                    )
                    st.session_state.study_materials.append(
                        _material_from_record(stored)
                    )
                    st.success(f"Processed: {result['document']['name']}")
                    record_completed_activity(
                        "study_material_uploaded",
                        "General",
                        result["document"]["name"],
                        0,
                        result["document"]["type"],
                    )
            except DocumentExtractionError as exc:
                st.error(f"{uploaded.name}: {exc}")

    documents = st.session_state.study_materials
    if not documents:
        st.info("No study materials uploaded yet.")
        st.caption("Supported formats: PDF, DOCX, and TXT. Maximum file size: 10 MB.")
        return

    st.subheader("Uploaded materials")
    st.caption("Only checked documents are included as context in supported study features.")
    material_names = {item["id"]: item["name"] for item in documents}
    selected = st.multiselect(
        "Select documents to provide context",
        options=[item["id"] for item in documents],
        format_func=lambda document_id: material_names[document_id],
        default=st.session_state.get("study_material_selection", []),
        key="study_material_selection_control",
    )
    st.session_state.study_material_selection = [
        document_id for document_id in selected if document_id in material_names
    ]

    for document in documents:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{document['name']}**")
                st.caption(
                    f"{document['type']} · {document['size'] / 1024:.0f} KB · "
                    f"{'Extracted text available' if document['text'] else 'No extracted text'}"
                )
                st.badge(document["status"], color="green", icon=":material/check_circle:")
                if st.button(
                    "Remove",
                    icon=":material/delete:",
                    key=f"remove_material_{document['id']}",
                ):
                    try:
                        remaining = remove_document(
                            document["id"],
                            st.session_state.study_materials,
                            STUDY_MATERIALS_DIR,
                        )
                        database.delete_study_material(document["id"])
                        st.session_state.study_materials = remaining
                        st.session_state.study_material_selection = [
                            document_id
                            for document_id in st.session_state.study_material_selection
                            if document_id != document["id"]
                        ]
                        st.rerun()
                    except OSError:
                        st.error(
                            "Could not remove this document from local storage "
                            f"({type(exc).__name__})."
                        )
            with st.expander("Preview extracted text"):
                st.text_area(
                    "Extracted text",
                    document["text"][:5000],
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"preview_material_{document['id']}",
                )

    st.divider()
    st.subheader("Ask selected materials")
    question = st.text_input(
        "Question",
        placeholder="Ask a question that should be answered from the selected documents",
        key="study_material_question",
    )
    if _ai_action_clicked(
        "ask_materials",
        (
            tuple(st.session_state.get("study_material_selection", [])),
            question,
        ),
        "Answer from documents",
        icon=":material/help:",
        type="primary",
        key="ask_materials",
    ):
        try:
            question = validate_text(question, "Question", 3, 5000)
            context = selected_study_context(question)
            if not context:
                st.error("Select at least one document with extracted text.")
            else:
                result = answer_grounded_question(engine, question, context)
                st.markdown(result["text"])
                record_activity("Study Materials", "Answered a grounded document question")
                record_completed_activity(
                    "document_question",
                    "Study Materials",
                    question[:80],
                )
        except ValueError as exc:
            st.error(str(exc))
        except RuntimeError as exc:
            _show_ai_error(exc)

def page_progress():
    page_header(
        "My Progress",
        "Review learning activity recorded from completed work in this app.",
        ":material/monitoring:",
    )

    summary = get_learning_summary(database)
    if (
        summary["study_sessions"] == 0
        and summary["quizzes_attempted"] == 0
        and summary["topics_completed"] == 0
    ):
        st.info(
            "No learning activity has been recorded yet. Complete a live Study Assistant "
            "question, submit a live quiz, review flashcards, or mark a topic complete."
        )

    columns = st.columns(4)
    columns[0].metric("Study sessions", summary["study_sessions"])
    columns[1].metric("Study time", f"{summary['study_minutes']:.1f} min")
    columns[2].metric("Quizzes", summary["quizzes_attempted"])
    columns[3].metric("Average score", f"{summary['average_quiz_score']:.1f}%")

    columns = st.columns(4)
    columns[0].metric("Quiz accuracy", f"{summary['quiz_accuracy']:.1f}%")
    columns[1].metric("Topics completed", summary["topics_completed"])
    columns[2].metric("Learning streak", f"{summary['current_streak']} day(s)")
    columns[3].metric("Experience points", history_store.get_xp_total())

    st.subheader("Learning activity")
    daily = get_daily_activity(database, 14)
    if daily["activity"].sum() == 0:
        st.caption("Daily activity will appear after meaningful learning actions are recorded.")
    else:
        fig = px.line(
            daily,
            x="date",
            y="activity",
            markers=True,
            title="Daily recorded activity",
        )
        fig.update_layout(template="plotly_dark", xaxis_title="Date", yaxis_title="Activities")
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Daily recorded learning activity over the last two weeks",
        )

    daily_study_time = get_daily_study_time(database, 14)
    if daily_study_time["minutes"].sum() > 0:
        fig = px.line(
            daily_study_time,
            x="date",
            y="minutes",
            markers=True,
            title="Measured focused study time",
        )
        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Minutes",
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Measured focused study minutes per day over the last two weeks",
        )
    else:
        st.caption("Start and finish a focused study timer to record study-time trends.")

    quiz_trend = get_quiz_trend(database)
    subject_progress = get_subject_progress(database)
    study_time = get_study_time_distribution(database)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("**Quiz performance trend**")
        if quiz_trend.empty:
            st.caption("Submit a live quiz to start a performance trend.")
        else:
            fig = px.line(
                quiz_trend,
                x="attempt",
                y="accuracy",
                color="subject",
                markers=True,
                hover_data=["topic", "date"],
            )
            fig.update_layout(template="plotly_dark", yaxis_range=[0, 100])
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Quiz accuracy over recorded quiz attempts, grouped by subject",
            )

    with chart_col2:
        st.markdown("**Subject-wise quiz accuracy**")
        if subject_progress.empty:
            st.caption("Subject performance appears after quizzes or topic tracking.")
        else:
            fig = px.bar(
                subject_progress,
                x="subject",
                y="quiz_accuracy",
                text="quiz_accuracy",
                range_y=[0, 100],
            )
            fig.update_layout(template="plotly_dark", yaxis_title="Accuracy (%)")
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Recorded quiz accuracy by engineering subject",
            )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("**Study time by subject**")
        if study_time.empty:
            st.caption("Measured study sessions will appear here.")
        else:
            fig = px.pie(study_time, names="subject", values="minutes", hole=0.45)
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Measured study time distribution across subjects",
            )

    with chart_col2:
        st.markdown("**Topic completion**")
        if subject_progress.empty:
            st.caption("No topics are currently tracked.")
        else:
            fig = px.bar(
                subject_progress,
                x="subject",
                y=["topics_completed", "topics_remaining"],
                barmode="stack",
            )
            fig.update_layout(template="plotly_dark", yaxis_title="Topics")
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Completed and remaining manually tracked topics by subject",
            )

    st.subheader("Subjects and topics")
    if subject_progress.empty:
        st.info("Add a subject and topic below to begin tracking completion.")
    else:
        display_progress = subject_progress[
            ["subject", "topics_completed", "topics_remaining",
             "topic_completion_percent",
             "quiz_attempts", "quiz_accuracy", "study_minutes"]
        ].rename(columns={
            "topics_completed": "Topics completed",
            "topics_remaining": "Topics remaining",
            "topic_completion_percent": "Topic completion (%)",
            "quiz_attempts": "Quiz attempts",
            "quiz_accuracy": "Quiz accuracy (%)",
            "study_minutes": "Study minutes",
        })
        st.dataframe(
            display_progress,
            hide_index=True,
            width="stretch",
            alt="Subject-wise recorded quiz, study time, and topic completion progress",
        )

    topic_col1, topic_col2 = st.columns(2)
    with topic_col1:
        subject = st.text_input("Subject", key="progress_subject", placeholder="e.g. Control Systems")
        topic = st.text_input("Topic", key="progress_topic", placeholder="e.g. PID controllers")
        if st.button("Track topic", icon=":material/add:", key="track_topic"):
            try:
                history_store.set_topic_completed(subject, topic, False)
                st.success("Topic added to tracking.")
            except ValueError as exc:
                st.error(str(exc))
    with topic_col2:
        completed_topic_frame = get_completed_topics(database)
        if completed_topic_frame.empty:
            st.caption("No topics have been manually completed.")
        else:
            st.markdown("**Recently completed**")
            for row in completed_topic_frame.head(5).itertuples(index=False):
                st.write(f"{row.subject} — {row.topic}")

        complete_subject = st.text_input("Completed subject", key="complete_subject")
        complete_topic = st.text_input("Completed topic", key="complete_topic")
        if st.button("Mark completed", icon=":material/check_circle:", key="mark_topic_completed"):
            try:
                history_store.set_topic_completed(
                    complete_subject,
                    complete_topic,
                    True,
                )
                record_completed_activity(
                    "topic_completed",
                    complete_subject,
                    complete_topic,
                    0,
                    reward_key=(
                        "topic:"
                        f"{' '.join(complete_subject.split()).casefold()}:"
                        f"{' '.join(complete_topic.split()).casefold()}"
                    ),
                )
                st.success("Topic marked as completed.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.subheader("Goals")
    goal_type = st.selectbox(
        "Goal type",
        ["daily_minutes", "weekly_minutes", "subject_topics"],
        key="goal_type",
    )
    goal_subject = st.text_input("Goal subject (leave blank for all subjects)", key="goal_subject")
    target_value = st.number_input("Target", min_value=1, max_value=1000, value=30, step=1, key="goal_target")
    if st.button("Add goal", icon=":material/add_task:", key="add_goal"):
        history_store.set_study_goal(
            goal_type,
            int(target_value),
            goal_subject.strip(),
            date.today().isoformat(),
        )
        st.success("Study goal added.")
        st.rerun()

    goals = get_goals(database)
    if goals.empty:
        st.caption("No study goals are set.")
    else:
        for goal in goals.head(10).to_dict("records"):
            current, target = calculate_goal_progress(database, goal)
            percentage = min(100, round(current / target * 100))
            label = {
                "daily_minutes": "Daily study time",
                "weekly_minutes": "Weekly study time",
                "subject_topics": "Subject topic completion",
            }[goal["goal_type"]]
            st.markdown(f"**{label} — {goal['subject']}**")
            st.progress(percentage / 100, text=f"{current} / {target}")

    suggestions = get_revision_suggestions(database)
    st.subheader("Revision suggestions")
    if suggestions:
        for suggestion in suggestions:
            st.warning(suggestion)
    else:
        st.caption("Complete more live quizzes to receive data-based revision suggestions.")

    st.subheader("Achievement history")
    achievements = history_store.get_achievements()
    if achievements:
        for achievement in achievements:
            st.markdown(
                f":material/emoji_events: **{achievement['name']}** — "
                f"{achievement['description']} · {achievement['unlocked_at']}"
            )
    else:
        st.caption("No achievements unlocked yet. Complete learning activities to earn them.")

    st.subheader("Progress report")
    report_lines = [
        "# EngiMind AI Personal Progress Report",
        "",
        f"Study sessions: {summary['study_sessions']}",
        f"Study time: {summary['study_minutes']:.1f} minutes",
        f"Quizzes attempted: {summary['quizzes_attempted']}",
        f"Average quiz score: {summary['average_quiz_score']:.1f}%",
        f"Overall quiz accuracy: {summary['quiz_accuracy']:.1f}%",
        f"Topics completed: {summary['topics_completed']}",
        f"Current learning streak: {summary['current_streak']} day(s)",
        f"Experience points: {history_store.get_xp_total()}",
        "",
        "## Subject-wise progress",
    ]
    if subject_progress.empty:
        report_lines.append("No subject progress recorded.")
    else:
        for row in subject_progress.itertuples(index=False):
            report_lines.append(
                f"{row.subject}: {row.topics_completed} completed, "
                f"{row.topics_remaining} remaining, "
                f"{row.topic_completion_percent:.1f}% topic completion, "
                f"{row.quiz_accuracy:.1f}% quiz accuracy"
            )
    report_lines.extend(["", "## Areas needing improvement"])
    report_lines.extend(suggestions or ["No low-performance areas identified from recorded quiz data."])
    report_lines.extend(["", "## Achievements"])
    report_lines.extend(
        [
            f"{item['name']} — {item['unlocked_at']}"
            for item in achievements
        ]
        or ["No achievements unlocked."]
    )
    st.download_button(
        "Download progress report",
        "\n".join(report_lines),
        file_name="engimind_progress_report.txt",
        mime="text/plain",
        icon=":material/download:",
        key="download_progress_report",
    )

def page_about():
    page_header(
        "Settings & About",
        "Application configuration and information about how EngiMind AI handles your study data.",
        ":material/settings:",
    )
    with st.container(border=True):
        st.subheader("AI configuration")
        st.write(f"Provider: **{AI_PROVIDER.title()}**")
        st.write(f"Model: **{GEMINI_MODEL}**")
        configuration_status = (
            "Gemini credentials are configured"
            if engine.provider_configured
            else "Gemini credentials are missing"
        )
        st.write(f"Configuration status: **{configuration_status}**")
        st.caption(
            "Gemini API errors are shown directly; no alternate response is substituted."
        )

    with st.container(border=True):
        st.subheader("Study data")
        st.write(
            "Student profiles, study activity, quiz attempts, goals, topic completion, "
            "achievements, and Study Materials metadata and extracted text are stored in "
            "the local SQLite database. Uploaded files are stored in a local per-profile folder."
        )
        st.caption(
            "Profiles are local conveniences, not password-protected accounts. Data is not "
            "synchronized to the cloud. Focused study time is recorded only when you start "
            "and finish a timer session."
        )

def page_prompt_engineering():
    page_header(
        "Prompt Studio",
        "Build a structured engineering prompt and compare prompt-writing techniques.",
        ":material/tune:",
    )
    tabs = st.tabs(["Prompt builder", "Prompt comparison", "Technique guide"])

    with tabs[0]:
        role = st.selectbox("AI role", ["Engineering Professor", "Mathematics Tutor", "Programming Instructor", "Digital Signal Processing Expert"])
        subject = choose_subject("Subject", "prompt_subject")
        topic = st.text_input("Topic", key="prompt_topic")
        task = st.text_input("Task", key="prompt_task", placeholder="Explain, compare, derive, or debug")
        level = st.selectbox("Academic level", DIFFICULTY_LEVELS)
        style = st.selectbox("Explanation style", EXPLANATION_STYLES)
        output_format = st.selectbox("Output format", ["Structured sections", "Table", "Bulleted summary", "Step-by-step solution"])
        constraints = st.text_area("Constraints", placeholder="Limit to 500 words; include formulas; require assumptions.")
        prompt = build_prompt(role, subject, topic or "General engineering topic", task or "Explain the topic",
                              level, style, output_format, constraints)
        st.code(prompt, language="text")
        st.download_button(
            "Download prompt",
            prompt,
            file_name="engimind_prompt.txt",
            mime="text/plain",
            icon=":material/download:",
            key="download_prompt",
        )

    with tabs[1]:
        comparison_topic = st.text_input("Topic to compare", "Digital filters", key="comparison_topic")
        basic = f"Explain {comparison_topic}"
        improved = f"Explain {comparison_topic} to an undergraduate engineering student with a definition, formula, example, and application."
        structured = zero_shot_prompt("Digital Signal Processing", comparison_topic, "How does a digital filter improve a signal?")
        few = few_shot_prompt("Digital Signal Processing", comparison_topic, "Compare FIR and IIR filters.")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Basic prompt**")
            st.code(basic)
            st.markdown("**Improved prompt**")
            st.code(improved)
        with col2:
            st.markdown("**Zero-shot prompt**")
            st.code(structured)
            st.markdown("**Few-shot prompt**")
            st.code(few)
        prompt_variants = [
            ("Basic prompt", basic),
            ("Improved prompt", improved),
            ("Structured engineering prompt", structured),
        ]
        if _ai_action_clicked(
            "prompt_comparison",
            comparison_topic,
            "Run comparison (3 Gemini requests)",
            icon=":material/compare:",
            key="generate_comparison",
        ):
            try:
                for title, comparison_prompt in prompt_variants:
                    with st.status(f"Requesting {title.lower()}", state="running") as status:
                        result = engine.generate(comparison_prompt, "study")
                        status.update(label=f"{title} response ready", state="complete")
                        st.markdown(f"#### {title} response")
                        st.markdown(result["text"])
                record_activity(
                    "Prompt Studio",
                    "Ran a prompt comparison using three live Gemini requests",
                )
                record_completed_activity(
                    "prompt_comparison",
                    "General",
                    comparison_topic,
                    0,
                )
            except Exception as exc:
                _show_ai_error(exc)

    with tabs[2]:
        st.markdown(
            """
            - **Zero-shot:** asks the model to solve a task without examples.
            - **Few-shot:** includes representative input-output examples.
            - **Role-based:** assigns an expert role and teaching perspective.
            - **Contextual:** supplies subject, level, and learner requirements.
            - **Structured:** specifies sections and output shape.
            - **Constraint-based:** controls length, depth, format, and assumptions.
            """
        )

home = st.Page(page_home, title="Home", icon=":material/home:", default=True)
study = st.Page(page_study, title="Study Assistant", icon=":material/smart_toy:")
numerical = st.Page(page_numerical, title="Numerical Solver", icon=":material/calculate:")
notes = st.Page(page_notes, title="Notes Generator", icon=":material/description:")
quiz = st.Page(page_quiz, title="Quiz Generator", icon=":material/quiz:")
flashcards = st.Page(page_flashcards, title="Flashcards", icon=":material/style:")
code = st.Page(page_code, title="Code Assistant", icon=":material/code:")
pdf = st.Page(page_pdf, title="PDF Analyzer", icon=":material/document_scanner:")
study_materials = st.Page(page_study_materials, title="Study Materials", icon=":material/library_books:")
my_progress = st.Page(page_progress, title="My Progress", icon=":material/monitoring:")
prompt = st.Page(page_prompt_engineering, title="Prompt Studio", icon=":material/tune:")
about = st.Page(page_about, title="Settings & About", icon=":material/settings:")

navigation = st.navigation({
    "Workspace": [home, study, study_materials, my_progress, numerical, notes, quiz, flashcards, code, pdf],
    "Engineering tools": [prompt],
    "About": [about],
})

with st.sidebar:
    st.markdown("### :material/school: EngiMind AI")
    st.caption(f"Student workspace · {active_profile['name']}")
    active_study_session = st.session_state.get("active_study_session")
    if active_study_session:
        elapsed_now = max(
            0, int(time.monotonic() - active_study_session["started_monotonic"])
        )
        st.info(
            f"Focused session · {active_study_session['subject']} · "
            f"{elapsed_now // 60} min",
            icon=":material/timer:",
        )
        if st.button(
            "Finish study session",
            icon=":material/stop_circle:",
            width="stretch",
        ):
            elapsed = max(
                0,
                int(time.monotonic() - active_study_session["started_monotonic"]),
            )
            st.session_state.pop("active_study_session", None)
            if elapsed > 0:
                ended_at = datetime.now().isoformat(timespec="seconds")
                activity_id = history_store.record_learning_activity(
                    "focused_study",
                    active_study_session["subject"],
                    active_study_session["topic"],
                    elapsed // 60,
                    str(elapsed),
                )
                history_store.record_study_session(
                    active_study_session["subject"],
                    active_study_session["topic"],
                    elapsed,
                    active_study_session["started_at"],
                    ended_at,
                )
                record_activity(
                    "Focused Study",
                    f"Studied {active_study_session['topic'] or 'a selected subject'} "
                    f"for {elapsed // 60} min",
                )
                if elapsed >= 300:
                    _award_activity_reward(
                        f"focused-study:{activity_id}",
                        "focused_study",
                        "Completed a focused study session",
                    )
                st.toast("Study session recorded.", icon=":material/check_circle:")
            st.rerun()
    else:
        with st.expander("Start a focused study session", expanded=False):
            with st.form("focused_study_timer"):
                selected_subject = st.selectbox(
                    "Subject",
                    SUBJECTS + ["Other"],
                    key="timer_subject",
                )
                timer_topic = st.text_input(
                    "Topic (optional)",
                    placeholder="e.g. Kirchhoff's laws",
                    key="timer_topic",
                )
                custom_subject = ""
                if selected_subject == "Other":
                    custom_subject = st.text_input(
                        "Enter subject",
                        key="timer_custom_subject",
                    )
                start_timer = st.form_submit_button(
                    "Start session",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                )
            if start_timer:
                subject_value = (
                    custom_subject.strip()
                    if selected_subject == "Other"
                    else selected_subject
                )
                if not subject_value:
                    st.error("Enter a subject before starting a study session.")
                else:
                    st.session_state.active_study_session = {
                        "subject": subject_value,
                        "topic": timer_topic.strip(),
                        "started_monotonic": time.monotonic(),
                        "started_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    st.rerun()
    selected_profile_id = st.selectbox(
        "Switch student profile",
        options=[profile["id"] for profile in profiles],
        index=[profile["id"] for profile in profiles].index(active_student_id),
        format_func=lambda value: profile_by_id[value]["name"],
        key="active_profile_selector",
        disabled=bool(active_study_session),
    )
    if selected_profile_id != active_student_id:
        st.session_state.pending_profile_action = selected_profile_id
        st.rerun()
    if st.button(
        "Sign out / switch student",
        icon=":material/swap_horiz:",
        width="stretch",
        disabled=bool(active_study_session),
    ):
        st.session_state.pending_profile_action = ""
        st.rerun()

navigation.run()
