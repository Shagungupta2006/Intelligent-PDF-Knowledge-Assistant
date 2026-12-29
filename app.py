
import os
import json
import re
import tempfile
import requests
import streamlit as st

from pdf_processor import extract_text_from_file
from text_chunker import create_chunks
from vector_store import (
    create_embeddings,
    create_faiss_index,
    embed_query
)


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

# This model is already installed on your computer.
OLLAMA_MODEL = "qwen2.5:3b"

SUPPORTED_EXTENSIONS = [
    "pdf", "docx", "txt", "pptx", "xlsx", "csv", "md"
]

st.set_page_config(
    page_title="Intelligent Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "chunks": [],
    "index": None,
    "file_names": [],
    "processed": False,
    "chat_history": [],
    "summary": "",
    "test_questions": [],
    "test_started": False,
    "test_submitted": False,
    "test_result": None
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# OLLAMA CONNECTION
# ============================================================

def ollama_chat(
    messages,
    temperature=0.1,
    max_tokens=350,
    json_mode=False
):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_ctx": 1536,
            "num_predict": max_tokens,
            "num_thread": 2
        }
    }

    if json_mode:
        payload["format"] = "json"

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(10, 180)
        )

        response.raise_for_status()

        result = response.json()

        content = result.get("message", {}).get("content", "")

        if not content:
            st.error("Ollama returned an empty response.")
            return ""

        return content.strip()

    except requests.exceptions.Timeout:
        st.error("AI request timed out. Please try again.")
        return ""

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        )
        return ""

    except requests.exceptions.RequestException as error:
        st.error(f"Ollama connection error: {error}")
        return ""

    except (KeyError, ValueError) as error:
        st.error(f"Invalid Ollama response: {error}")
        return ""


# ============================================================
# JSON RESPONSE PARSER
# ============================================================

def parse_json_response(response):

    if not response:
        return {}

    try:
        data = json.loads(response)

        if isinstance(data, dict):
            return data

    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(
        r"\{.*\}",
        str(response),
        re.DOTALL
    )

    if match:
        try:
            data = json.loads(match.group(0))

            if isinstance(data, dict):
                return data

        except json.JSONDecodeError:
            pass

    return {}


# ============================================================
# DOCUMENT CONTEXT
# ============================================================

def build_context(chunks):

    parts = []

    for i, chunk in enumerate(chunks, start=1):

        source = chunk.get("source", "Document")
        page = chunk.get("page", "Unknown")
        section = chunk.get("section", "General")
        text = chunk.get("text", "")

        parts.append(
            f"[Source {i}: {source}, "
            f"Page/Section {page}, "
            f"Topic: {section}]\n{text}"
        )

    return "\n\n".join(parts)


# ============================================================
# DOCUMENT SEARCH
# ============================================================

def search_documents(question, top_k=5):

    index = st.session_state.index
    chunks = st.session_state.chunks

    if index is None or not chunks:
        return []

    query_embedding = embed_query(question)

    count = min(top_k, index.ntotal)

    if count <= 0:
        return []

    distances, indices = index.search(
        query_embedding,
        count
    )

    results = []

    for distance, idx in zip(distances[0], indices[0]):

        if idx < 0 or idx >= len(chunks):
            continue

        result = dict(chunks[idx])
        result["similarity"] = float(distance)

        results.append(result)

    return results


# ============================================================
# AI SUMMARY
# ============================================================

def generate_summary(chunks, progress_callback=None):

    if not chunks:
        return "No readable content found."

    try:

        # Select four representative chunks.
        max_chunks = 4

        if len(chunks) > max_chunks:

            step = (len(chunks) - 1) / (max_chunks - 1)

            selected = [
                chunks[round(i * step)]
                for i in range(max_chunks)
            ]

        else:
            selected = chunks[:]

        # Copy chunks to protect original document data.
        selected = [
            dict(chunk)
            for chunk in selected
        ]

        # Limit text sent to the local AI.
        for chunk in selected:
            chunk["text"] = str(
                chunk.get("text", "")
            )[:600]

        context = build_context(selected)

        if not context.strip():
            return "No readable text available."

        prompt = f"""
Create a concise educational summary.

Use these headings:

1. Overview
2. Main Topics
3. Important Definitions
4. Key Takeaways

Instructions:
- Use simple language.
- Use bullet points.
- Use only the supplied document.
- Do not invent facts.
- Avoid unnecessary repetition.
- Keep the summary concise.

DOCUMENT:

{context}
"""

        if progress_callback:
            progress_callback(0.2)

        summary = ollama_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a concise and accurate "
                        "educational document summarizer."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=350
        )

        if progress_callback:
            progress_callback(1.0)

        if not summary:
            return "Summary generation failed. Please try again."

        return summary

    except Exception as error:

        st.error(f"Summary error: {error}")

        return "Unable to generate summary."


# ============================================================
# AI TEST GENERATOR
# ============================================================

def generate_test(chunks, number_of_questions, test_type):

    if not chunks:
        return []

    # Use a limited number of representative chunks.
    selected = chunks[:]

    if len(selected) > 6:

        step = len(selected) / 6

        selected = [
            selected[int(i * step)]
            for i in range(6)
        ]

    selected = [
        dict(chunk)
        for chunk in selected
    ]

    for chunk in selected:
        chunk["text"] = str(
            chunk.get("text", "")
        )[:700]

    context = build_context(selected)

    prompt = f"""
Create exactly {number_of_questions} educational questions.

Test type: {test_type}

Rules:

For MCQ:
- Give four different options.
- Only one option must be correct.
- correct_answer must exactly match an option.

For Short Answer:
- Ask a clear question.
- Give an accurate expected answer.

For Both:
- Mix MCQ and Short Answer questions.

Other rules:
- Use only the supplied document.
- Do not invent facts.
- Avoid duplicate questions.
- Use simple language.

Return valid JSON in this format:

{{
    "questions": [
        {{
            "type": "MCQ",
            "question": "Question text",
            "options": [
                "Option A",
                "Option B",
                "Option C",
                "Option D"
            ],
            "correct_answer": "Option A"
        }},
        {{
            "type": "Short Answer",
            "question": "Question text",
            "options": [],
            "correct_answer": "Expected answer"
        }}
    ]
}}

DOCUMENT:

{context}
"""

    response = ollama_chat(
        [
            {
                "role": "system",
                "content": (
                    "You are an educational question generator. "
                    "Return valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=1200,
        json_mode=True
    )

    data = parse_json_response(response)

    questions = data.get("questions", [])

    if not isinstance(questions, list):
        return []

    valid_questions = []

    for item in questions:

        if not isinstance(item, dict):
            continue

        q_type = item.get("type")

        question = str(
            item.get("question", "")
        ).strip()

        answer = str(
            item.get("correct_answer", "")
        ).strip()

        options = item.get("options", [])

        if q_type not in ["MCQ", "Short Answer"]:
            continue

        if not question or not answer:
            continue

        if q_type == "MCQ":

            if not isinstance(options, list):
                continue

            options = [
                str(option).strip()
                for option in options
                if str(option).strip()
            ]

            options = list(dict.fromkeys(options))

            if len(options) != 4:
                continue

            if answer not in options:
                continue

        else:
            options = []

        valid_questions.append({
            "type": q_type,
            "question": question,
            "options": options,
            "correct_answer": answer
        })

    return valid_questions[:number_of_questions]


# ============================================================
# SHORT ANSWER EVALUATION
# ============================================================

def evaluate_short_answer(
    question,
    user_answer,
    correct_answer
):

    prompt = f"""
Evaluate the student's answer.

Question:
{question}

Expected answer:
{correct_answer}

Student answer:
{user_answer}

Rules:
- Judge meaning, not exact wording.
- Accept correct explanations in different words.
- Do not accept unrelated answers.
- Be fair.

Return JSON:

{{
    "is_correct": true,
    "feedback": "Short explanation"
}}
"""

    response = ollama_chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a fair teacher evaluating "
                    "educational answers."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=200,
        json_mode=True
    )

    data = parse_json_response(response)

    return {
        "is_correct": bool(
            data.get("is_correct", False)
        ),
        "feedback": str(
            data.get("feedback", "Answer evaluated.")
        )
    }


# ============================================================
# HEADER
# ============================================================

st.title("📚 Intelligent Knowledge Assistant")

st.write(
    "Upload documents, generate AI summaries, "
    "test your knowledge and chat with your documents."
)

st.caption(
    f"Local AI Model: {OLLAMA_MODEL} | "
    "Powered by Ollama"
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📂 Uploaded Files")

    if st.session_state.file_names:

        for name in st.session_state.file_names:
            st.write(f"📄 {name}")

    else:
        st.info("No files uploaded.")

    st.divider()

    st.header("📊 Statistics")

    if st.session_state.processed:

        st.metric(
            "Files",
            len(st.session_state.file_names)
        )

        st.metric(
            "Chunks",
            len(st.session_state.chunks)
        )

    st.divider()

    if st.button(
        "🗑️ Clear All",
        use_container_width=True
    ):

        for key, value in DEFAULTS.items():
            st.session_state[key] = value

        st.rerun()


# ============================================================
# UPLOAD DOCUMENTS
# ============================================================

st.header("📂 Upload Documents")

uploaded_files = st.file_uploader(
    "Select one or more documents",
    type=SUPPORTED_EXTENSIONS,
    accept_multiple_files=True
)

st.caption(
    "Supported formats: PDF, DOCX, TXT, PPTX, XLSX, CSV, MD"
)


# ============================================================
# PROCESS DOCUMENTS
# ============================================================

if uploaded_files:

    st.write(
        f"**{len(uploaded_files)} file(s) selected**"
    )

    if st.button(
        "🚀 Process Files",
        type="primary"
    ):

        all_chunks = []
        file_names = []
        errors = []

        progress = st.progress(0)
        status = st.empty()

        for i, uploaded_file in enumerate(uploaded_files):

            file_name = uploaded_file.name
            file_names.append(file_name)

            extension = os.path.splitext(
                file_name
            )[1]

            temp_path = None

            try:

                status.write(
                    f"Reading {file_name}..."
                )

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    temp_path = temp_file.name

                pages = extract_text_from_file(
                    temp_path
                )

                chunks = create_chunks(pages)

                for chunk in chunks:
                    chunk["source"] = file_name

                all_chunks.extend(chunks)

                if not chunks:
                    errors.append(
                        f"{file_name}: No readable text found."
                    )

            except Exception as error:

                errors.append(
                    f"{file_name}: {error}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            progress.progress(
                (i + 1) / len(uploaded_files)
            )

        if all_chunks:

            try:

                status.write(
                    "Creating document embeddings..."
                )

                embeddings = create_embeddings(
                    all_chunks
                )

                status.write(
                    "Building search index..."
                )

                index = create_faiss_index(
                    embeddings
                )

                st.session_state.chunks = all_chunks
                st.session_state.index = index
                st.session_state.file_names = file_names
                st.session_state.processed = True

                st.session_state.chat_history = []
                st.session_state.summary = ""
                st.session_state.test_questions = []
                st.session_state.test_started = False
                st.session_state.test_submitted = False
                st.session_state.test_result = None

                status.success(
                    "Document processing completed!"
                )

                st.success(
                    f"Successfully processed "
                    f"{len(all_chunks)} chunks."
                )

            except Exception as error:

                st.error(
                    f"Index creation failed: {error}"
                )

        else:

            st.error(
                "No readable document content was found."
            )

        for error in errors:
            st.warning(error)


# ============================================================
# MAIN FEATURES
# ============================================================

if st.session_state.processed:

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "📝 Summary",
        "🧠 Generate Test",
        "💬 Chat"
    ])


    # ========================================================
    # SUMMARY TAB
    # ========================================================

    with tab1:

        st.header("📝 Document Summary")

        st.write(
            "Generate a structured summary "
            "using your uploaded documents."
        )

        if st.button(
            "✨ Generate Summary",
            key="summary_button"
        ):

            summary_progress = st.progress(0)
            summary_status = st.empty()

            try:

                with st.spinner(
                    "AI is generating your summary..."
                ):

                    def update_summary_progress(value):
                        summary_progress.progress(value)

                    summary = generate_summary(
                        st.session_state.chunks,
                        update_summary_progress
                    )

                    st.session_state.summary = summary

                summary_status.success(
                    "Summary generation completed!"
                )

            except Exception as error:

                summary_status.error(
                    f"Summary error: {error}"
                )

        if st.session_state.summary:

            st.divider()

            st.subheader("📖 Your Summary")

            st.markdown(
                st.session_state.summary
            )


    # ========================================================
    # TEST TAB
    # ========================================================

    with tab2:

        st.header("🧠 Generate Test")

        st.write(
            "Generate questions from your uploaded documents."
        )

        test_type = st.radio(
            "Choose test type",
            ["MCQ", "Short Answer", "Both"],
            horizontal=True,
            key="test_type"
        )

        number_of_questions = st.selectbox(
            "Number of questions",
            [5, 10],
            key="question_count"
        )

        if st.button(
            "🧠 Generate Test",
            key="generate_test_button"
        ):

            try:

                with st.spinner(
                    "AI is preparing your questions..."
                ):

                    questions = generate_test(
                        st.session_state.chunks,
                        number_of_questions,
                        test_type
                    )

                if len(questions) < number_of_questions:

                    st.warning(
                        f"AI generated {len(questions)} valid "
                        f"questions instead of {number_of_questions}."
                    )

                if questions:

                    st.session_state.test_questions = questions
                    st.session_state.test_started = True
                    st.session_state.test_submitted = False
                    st.session_state.test_result = None

                    st.rerun()

                else:

                    st.error(
                        "No valid questions were generated. "
                        "Please try again."
                    )

            except Exception as error:

                st.error(
                    f"Test generation error: {error}"
                )

        # DISPLAY QUESTIONS

        if st.session_state.test_started:

            questions = st.session_state.test_questions

            st.divider()

            st.subheader("📋 Your Test")

            if not st.session_state.test_submitted:

                st.warning(
                    "Correct answers are hidden until submission."
                )

            for i, item in enumerate(questions):

                st.markdown(
                    f"### Q{i + 1}. {item['question']}"
                )

                if item["type"] == "MCQ":

                    st.radio(
                        "Select your answer:",
                        item["options"],
                        index=None,
                        key=f"mcq_{i}",
                        disabled=st.session_state.test_submitted
                    )

                else:

                    st.text_area(
                        "Write your answer:",
                        key=f"short_{i}",
                        height=100,
                        disabled=st.session_state.test_submitted
                    )

                st.divider()

            # SUBMIT TEST

            if not st.session_state.test_submitted:

                if st.button(
                    "✅ Submit Test",
                    key="submit_test_button"
                ):

                    answers = []
                    all_answered = True

                    for i, item in enumerate(questions):

                        if item["type"] == "MCQ":

                            answer = st.session_state.get(
                                f"mcq_{i}"
                            )

                        else:

                            answer = st.session_state.get(
                                f"short_{i}",
                                ""
                            )

                        if not answer or not str(answer).strip():
                            all_answered = False

                        answers.append(answer)

                    if not all_answered:

                        st.error(
                            "Please answer all questions before submitting."
                        )

                    else:

                        details = []
                        score = 0

                        evaluation_progress = st.progress(0)

                        try:

                            for i, item in enumerate(questions):

                                user_answer = answers[i]

                                correct_answer = item[
                                    "correct_answer"
                                ]

                                if item["type"] == "MCQ":

                                    is_correct = (
                                        user_answer == correct_answer
                                    )

                                    feedback = (
                                        "Correct answer."
                                        if is_correct
                                        else "The selected option is incorrect."
                                    )

                                else:

                                    with st.spinner(
                                        f"Evaluating answer {i + 1}..."
                                    ):

                                        evaluation = evaluate_short_answer(
                                            item["question"],
                                            user_answer,
                                            correct_answer
                                        )

                                    is_correct = evaluation[
                                        "is_correct"
                                    ]

                                    feedback = evaluation[
                                        "feedback"
                                    ]

                                if is_correct:
                                    score += 1

                                details.append({
                                    "question": item["question"],
                                    "type": item["type"],
                                    "user_answer": user_answer,
                                    "correct_answer": correct_answer,
                                    "is_correct": is_correct,
                                    "feedback": feedback
                                })

                                evaluation_progress.progress(
                                    (i + 1) / len(questions)
                                )

                            total = len(questions)

                            st.session_state.test_result = {
                                "score": score,
                                "total": total,
                                "percentage": (
                                    score / total * 100
                                ),
                                "details": details
                            }

                            st.session_state.test_submitted = True

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Could not evaluate the test: {error}"
                            )

            # TEST RESULTS

            if st.session_state.test_submitted:

                result = st.session_state.test_result

                st.divider()

                st.header("🏆 Test Result")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Score",
                        f"{result['score']}/{result['total']}"
                    )

                with col2:

                    st.metric(
                        "Percentage",
                        f"{result['percentage']:.1f}%"
                    )

                with col3:

                    percentage = result["percentage"]

                    if percentage >= 80:
                        performance = "Excellent"

                    elif percentage >= 60:
                        performance = "Good"

                    elif percentage >= 40:
                        performance = "Average"

                    else:
                        performance = "Needs Improvement"

                    st.metric(
                        "Performance",
                        performance
                    )

                if result["percentage"] >= 80:

                    st.success(
                        "Excellent performance!"
                    )

                    st.balloons()

                elif result["percentage"] >= 60:

                    st.info(
                        "Good work! Keep practicing."
                    )

                else:

                    st.warning(
                        "Keep practicing to improve your score."
                    )

                st.subheader("📊 Answer Review")

                for i, detail in enumerate(result["details"]):

                    if detail["is_correct"]:
                        st.success(f"Q{i + 1} — Correct")

                    else:
                        st.error(f"Q{i + 1} — Incorrect")

                    st.write(
                        f"**Your answer:** {detail['user_answer']}"
                    )

                    st.write(
                        f"**Expected answer:** "
                        f"{detail['correct_answer']}"
                    )

                    st.caption(
                        f"Feedback: {detail['feedback']}"
                    )

                    st.divider()

                if st.button(
                    "🔄 Generate New Test",
                    key="new_test_button"
                ):

                    st.session_state.test_questions = []
                    st.session_state.test_started = False
                    st.session_state.test_submitted = False
                    st.session_state.test_result = None

                    st.rerun()


    # ========================================================
    # CHAT TAB
    # ========================================================

    with tab3:

        st.header("💬 Chat with Your Documents")

        st.write(
            "Ask questions about your uploaded documents. "
            "AI will search relevant document sections."
        )

        # CHAT HISTORY

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(
                    message["content"]
                )

                if message.get("sources"):
                    st.caption(message["sources"])

        # USER QUESTION

        question = st.chat_input(
            "Ask something about your documents..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner(
                        "Searching documents and generating answer..."
                    ):

                        results = search_documents(
                            question,
                            top_k=5
                        )

                        if not results:

                            answer = (
                                "I couldn't find relevant information "
                                "in your uploaded documents."
                            )

                            sources = ""

                        else:

                            context = build_context(results)

                            prompt = f"""
Answer the user's question using ONLY the
provided document context.

Rules:
- Use simple and clear language.
- Do not invent information.
- Use relevant examples from the document.
- If the answer is missing, say it is not available.
- Do not present guesses as facts.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}
"""

                            answer = ollama_chat(
                                [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are a document-based "
                                            "educational assistant."
                                        )
                                    },
                                    {
                                        "role": "user",
                                        "content": prompt
                                    }
                                ],
                                temperature=0.2,
                                max_tokens=500
                            )

                            if not answer:
                                answer = (
                                    "Unable to generate an answer. "
                                    "Please try again."
                                )

                            source_names = list(dict.fromkeys(
                                f"{item.get('source', 'Document')} "
                                f"(Page/Section "
                                f"{item.get('page', 'Unknown')})"
                                for item in results
                            ))

                            sources = (
                                "📄 Sources: "
                                + ", ".join(source_names)
                            )

                    st.markdown(answer)

                    if sources:
                        st.caption(sources)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = str(error)

                    st.error(error_message)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": ""
                    })
