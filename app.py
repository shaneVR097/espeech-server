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


def _normalize_question(question):
    text = question.strip().strip("?.,! ")
    text = re.sub(r"^(?:hey|ok|okay|google)\s+", "", text, flags=re.I)
    text = re.sub(
        r"^(?:what|who|where|when|which)\s+is\s+(?:the\s+)?",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"^(?:tell me about|describe|define|explain)\s+", "", text, flags=re.I)
    return text.strip("?.,! ")


def _wiki_summary(title):
    response = requests.get(
        "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title, safe=""),
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    return (response.json().get("extract") or "").strip()


def _wiki_search(query):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 3,
        },
        timeout=ANSWER_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    results = response.json().get("query", {}).get("search", [])
    return [item["title"] for item in results]


def _sentence_with(text, keyword):
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if keyword in sentence.lower():
            return sentence.strip()
    return ""


def lookup_answer(question):
    normalized = _normalize_question(question)
    if not normalized:
        return ""

    try:
        response = requests.get(
            "https://api.duckduckgo.com/",
            params={
                "q": normalized,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            },
            timeout=ANSWER_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        data = response.json()
        answer = (data.get("Answer") or data.get("AbstractText") or "").strip()
        if answer:
            return answer
        for topic in data.get("RelatedTopics", [])[:3]:
            text = (topic.get("Text") or "").strip()
            if text:
                return text
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("DuckDuckGo lookup failed: %s", exc)

    relation = re.match(
        r"^(capital|president|largest city|population) of (.+)$",
        normalized,
        re.I,
    )
    if relation:
        keyword, subject = relation.group(1).lower(), relation.group(2).strip()
        try:
            sentence = _sentence_with(_wiki_summary(subject), keyword)
            if sentence:
                return sentence
        except (requests.RequestException, ValueError) as exc:
            app.logger.warning("Wikipedia relation lookup failed: %s", exc)

    try:
        summary = _wiki_summary(normalized)
        if summary:
            return summary
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("Wikipedia summary lookup failed: %s", exc)

    try:
        titles = _wiki_search(normalized)
    except (requests.RequestException, ValueError) as exc:
        app.logger.warning("Wikipedia search failed: %s", exc)
        return ""

    for title in titles:
        try:
            summary = _wiki_summary(title)
            if summary:
                return summary
        except (requests.RequestException, ValueError):
            continue

    return ""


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
