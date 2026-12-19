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
    "gain",
    "gained",
    "get",
    "gets",
    "got",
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
    "win",
    "wins",
    "winner",
    "winners",
    "winning",
    "won",
    "why",
    "with",
}

TOKEN_CANON = {
    "won": "win",
    "wins": "win",
    "winner": "win",
    "winners": "win",
    "winning": "win",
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
MONTHS = (
    r"January|February|March|April|May|June|July|August|September|October|November|December"
)
DATE_CUE = re.compile(
    r"\b(?:" + MONTHS + r")\s+\d{1,2}\b|\b\d{1,2}\s+(?:" + MONTHS + r")\b",
    re.I,
)
WINNER_CUE = re.compile(
    r"\b(won|win|winner|winners|champion|champions|defeated|beat|lifted|claimed|victory)\b",
    re.I,
)


def _format_number(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


def _local_math(question):
    text = question.lower().replace(",", "").strip()
    percent = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(-?\d+(?:\.\d+)?)", text
    )
    if percent:
        value = float(percent.group(1)) * float(percent.group(2)) / 100
        return _format_number(value)

    operations = {
        "+": lambda a, b: a + b,
        "plus": lambda a, b: a + b,
        "add": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "minus": lambda a, b: a - b,
        "subtract": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "x": lambda a, b: a * b,
        "times": lambda a, b: a * b,
        "multiplied by": lambda a, b: a * b,
        "/": lambda a, b: a / b if b else None,
        "divided by": lambda a, b: a / b if b else None,
    }
    pattern = (
        r"(-?\d+(?:\.\d+)?)\s*"
        r"(multiplied by|divided by|plus|minus|subtract|add|times|[+\-*/x])"
        r"\s*(-?\d+(?:\.\d+)?)"
    )
    match = re.search(pattern, text)
    if not match:
        return ""
    operation = operations.get(match.group(2))
    if not operation:
        return ""
    value = operation(float(match.group(1)), float(match.group(3)))
    return _format_number(value) if value is not None else ""


def _tokens(text):
    return [
        TOKEN_CANON.get(word, word)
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


def _wiki_summary(title):
    response = requests.get(
        "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title, safe=""),
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    return (response.json().get("extract") or "").strip()


def _wiki_extracts(title):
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


def _ddg_answer(query):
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
        return answer, True
    answer = (data.get("AbstractText") or "").strip()
    if answer:
        return answer, False
    for topic in data.get("RelatedTopics", [])[:3]:
        text = _clean_snippet(topic.get("Text") or "")
        if text:
            return text, False
    return "", False


def _ddg_relevant(answer, keywords, qtype):
    text = answer.lower()
    coverage = sum(1 for word in keywords if word in text) / max(1, len(keywords))
    if coverage < 0.5:
        return False
    if qtype == "reason":
        return bool(REASON_CUE.search(answer))
    if qtype == "count":
        return bool(_count_values(answer))
    if qtype == "time":
        return bool(DATE_CUE.search(answer))
    if qtype == "winner":
        return bool(WINNER_CUE.search(answer))
    return True


def _satisfies(text, qtype):
    if not text:
        return False
    if qtype == "count":
        return bool(_count_values(text))
    if qtype == "time":
        return bool(re.search(r"\b(?:19|20)\d{2}\b", text))
    if qtype == "reason":
        return bool(REASON_CUE.search(text))
    if qtype == "winner":
        return bool(WINNER_CUE.search(text))
    return True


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
    if re.search(r"\b(who|which)\s+(won|wins|winner|claimed|lifted)\b|\bwho\s+was\s+the\s+winner\b", text):
        return "winner"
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
    title_words = set(re.findall(r"[a-z0-9]+", title))
    keyword_set = set(keywords)
    overlap = len(title_words & keyword_set) / max(1, len(title_words | keyword_set))
    score += 0.5 * overlap
    score += max(0.0, 0.25 - 0.05 * candidate.get("rank", 5))
    if qtype == "reason" and REASON_CUE.search(text):
        score += 0.8
    if qtype == "time" and DATE_CUE.search(text):
        score += 0.6
    if qtype == "winner" and WINNER_CUE.search(text):
        score += 0.6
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
    if qtype == "winner":
        if WINNER_CUE.search(text):
            score += 0.8
        if re.search(r"\b(defeated|beat)\b.*\bfinal\b", text):
            score += 0.7
        if re.search(r"\b(golden boot|hat-trick|player of the match|top scorer|most goals)\b", text):
            score -= 0.8
        if sentence[:1].isupper() and not re.match(
            r"^(?:The|A|An|After|During|In|This|It|French|English|German)\b",
            sentence,
        ):
            score += 0.3
    if qtype == "definition" and index == 0:
        score += 0.5
    if qtype == "time":
        if DATE_CUE.search(text):
            score += 0.5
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

    math_answer = _local_math(question)
    if math_answer:
        return math_answer

    keywords = _tokens(question)
    if not keywords:
        return ""

    qtype = _question_type(question)
    query = _search_query(question)
    try:
        answer, direct = _ddg_answer(query)
        relevant = _ddg_relevant(answer, keywords, qtype)
        if answer and (
            relevant and qtype != "winner"
            or (direct and qtype not in {"reason", "count", "winner"})
        ):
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
    text = ""
    try:
        text = _wiki_summary(best["title"])
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("Wikipedia summary lookup failed: %s", exc)

    if not _satisfies(text, qtype):
        try:
            extended = _wiki_extracts(best["title"])
            if _satisfies(extended, qtype) or len(extended) > len(text):
                text = extended
        except (requests.RequestException, ValueError) as exc:
            app.logger.warning("Wikipedia extract lookup failed: %s", exc)

    text = text or best["snippet"]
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
