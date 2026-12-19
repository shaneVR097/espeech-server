import io
import os
import re
from urllib.parse import quote

import requests
import speech_recognition as sr
from flask import Flask, jsonify, request

app = Flask(__name__)

MAX_AUDIO_BYTES = int(os.environ.get("ESPEECH_MAX_AUDIO_BYTES", "8000000"))
LANGUAGE = os.environ.get("ESPEECH_LANGUAGE", "en-US")
ANSWER_TIMEOUT = float(os.environ.get("ESPEECH_ANSWER_TIMEOUT", "5"))
APPEND_ANSWER = os.environ.get("ESPEECH_APPEND_ANSWER", "0").lower() in {
    "1",
    "true",
    "yes",
}

USER_AGENT = "ESpeechServer/1.0 (+https://github.com/TheZeroHz/ESpeechServer)"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "many",
    "much",
    "of",
    "on",
    "or",
    "parts",
    "part",
    "that",
    "the",
    "teh",
    "their",
    "there",
    "these",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

NUMBER_WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
}

NUMBER_VALUE = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}

COUNT_NOUNS = re.compile(
    r"\b(films?|movies?|episodes?|parts?|installments?|books?|seasons?)\b",
    re.I,
)
COUNT_PATTERN = re.compile(
    r"\b(\d{1,2}|"
    + "|".join(NUMBER_WORDS)
    + r")\b(?:\s+\w+){0,3}\s+"
    + r"(?:films?|movies?|episodes?|parts?|installments?|books?|seasons?)\b",
    re.I,
)
REASON_CUE = re.compile(
    r"\b(because|due to|caused by|scatter|scattering|diffuse|radiation|reason|occurs|results from|atmosphere)\b",
    re.I,
)


def _tokens(text):
    return [
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOPWORDS
    ]


def _search_query(question):
    return " ".join(_tokens(question)) or question.strip()


def _clean_snippet(snippet):
    return re.sub(r"<[^>]+>", "", snippet or "").strip()


def _wiki_search(query, limit=5):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": limit,
        },
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    results = response.json().get("query", {}).get("search", [])
    return [
        {
            "title": item["title"],
            "snippet": _clean_snippet(item.get("snippet")),
            "rank": rank,
        }
        for rank, item in enumerate(results)
    ]


def _wiki_intro(title):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
        },
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    if not pages:
        return ""
    return next(iter(pages.values())).get("extract", "").strip()


def _ddg_answer(query, only_answer=False):
    response = requests.get(
        "https://api.duckduckgo.com/",
        params={
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1,
        },
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    data = response.json()
    answer = (data.get("Answer") or "").strip()
    if answer:
        return answer
    if only_answer:
        return ""
    answer = (data.get("AbstractText") or "").strip()
    if answer:
        return answer
    for topic in data.get("RelatedTopics", [])[:3]:
        text = _clean_snippet(topic.get("Text") or "")
        if text:
            return text
    return ""


def _question_type(question):
    text = question.lower()
    if re.search(r"\bhow (many|much)\b", text):
        return "count"
    if re.search(r"\bwhy\b|\bhow does\b|\bwhat causes\b", text):
        return "reason"
    if re.search(r"\b(what is|what are|define|definition of)\b", text):
        return "definition"
    if re.search(r"\bwhen\b|\bwhat year\b", text):
        return "time"
    if re.search(r"\bwhere\b", text):
        return "place"
    if re.search(r"\bwho\b", text):
        return "person"
    return "general"


def _count_values(text):
    values = []
    for match in COUNT_PATTERN.finditer(text):
        token = match.group(1).lower()
        value = int(token) if token.isdigit() else NUMBER_VALUE.get(token)
        if value:
            values.append(value)
    return values


def _score_candidate(candidate, keywords, qtype):
    title = candidate["title"].lower()
    text = candidate["title"] + " " + candidate["snippet"]
    score = sum(1 for word in keywords if word in text.lower()) / max(1, len(keywords))
    score += 0.1 * sum(1 for word in keywords if word in title) / max(1, len(keywords))
    score += max(0.0, 0.25 - 0.05 * candidate.get("rank", 5))
    if qtype == "reason" and REASON_CUE.search(text):
        score += 0.8
    return score


def _score_sentence(sentence, keywords, qtype, index):
    text = sentence.lower()
    score = sum(1 for word in keywords if word in text) / max(1, len(keywords))
    if qtype == "count":
        numbers = _count_values(text)
        if numbers:
            score += 0.05 * max(numbers)
            if re.search(r"\b(final|last|total|altogether|in total)\b", text):
                score += 0.6
    if qtype == "reason" and REASON_CUE.search(text):
        score += 0.7
    if qtype == "definition" and index == 0:
        score += 0.5
    if qtype == "time":
        if re.search(r"\b(?:19|20)\d{2}\b", text):
            score += 0.3
        if re.search(
            r"\b(built|constructed|completed|erected|opened|founded|established|released|started|began)\b",
            text,
        ):
            score += 0.6
    if qtype == "general" and index == 0:
        score += 0.1
    return score


def lookup_answer(question):
    question = question.strip()
    if not question:
        return ""

    keywords = _tokens(question)
    if not keywords:
        return ""

    qtype = _question_type(question)
    query = _search_query(question)
    try:
        answer = _ddg_answer(query, only_answer=qtype in {"reason", "count"})
        if answer:
            return answer
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("DuckDuckGo lookup failed: %s", exc)

    candidates = []
    for search_text in (question, query):
        if not search_text or any(
            item.get("_search") == search_text for item in candidates
        ):
            continue
        try:
            results = _wiki_search(search_text)
        except (requests.RequestException, ValueError) as exc:
            app.logger.warning("Wikipedia search failed: %s", exc)
            continue
        for item in results:
            item["_search"] = search_text
        candidates.extend(results)

    seen = set()
    unique = []
    for candidate in candidates:
        if candidate["title"] in seen:
            continue
        seen.add(candidate["title"])
        unique.append(candidate)
    if not unique:
        return ""

    best = max(unique, key=lambda item: _score_candidate(item, keywords, qtype))
    try:
        intro = _wiki_intro(best["title"])
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("Wikipedia intro lookup failed: %s", exc)
        intro = ""

    text = intro or best["snippet"]
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()]
    if not sentences:
        return ""

    best_sentence = max(
        enumerate(sentences),
        key=lambda item: _score_sentence(item[1], keywords, qtype, item[0]),
    )[1]
    return best_sentence


@app.get("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.post("/uploadAudio")
def upload_audio():
    payload = request.get_data()
    if not payload:
        return jsonify({"transcription": "", "error": "empty audio payload"}), 400
    if len(payload) > MAX_AUDIO_BYTES:
        return jsonify({"transcription": "", "error": "audio payload too large"}), 413

    recognizer = sr.Recognizer()
    try:
        with io.BytesIO(payload) as wav_stream:
            with sr.AudioFile(wav_stream) as source:
                audio = recognizer.record(source)

        transcription = recognizer.recognize_google(audio, language=LANGUAGE)
        answer = lookup_answer(transcription)
        app.logger.info("Transcription: %s | Answer: %s", transcription, answer)

        result = {"transcription": transcription, "answer": answer}
        if APPEND_ANSWER and answer:
            result["transcription"] = f"{transcription} -> {answer}"
        return jsonify(result), 200
    except sr.UnknownValueError:
        return jsonify({"transcription": "", "error": "could not understand audio"}), 200
    except sr.RequestError as exc:
        return jsonify(
            {"transcription": "", "error": f"speech service error: {exc}"}
        ), 502
    except Exception as exc:
        app.logger.exception("Failed to process uploaded audio")
        return jsonify({"transcription": "", "error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8888"))
    print(f"Listening at http://0.0.0.0:{port}", flush=True)
    app.run(host="0.0.0.0", port=port)
