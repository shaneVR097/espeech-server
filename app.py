import io
import os

import speech_recognition as sr
from flask import Flask, jsonify, request

app = Flask(__name__)

MAX_AUDIO_BYTES = int(os.environ.get("ESPEECH_MAX_AUDIO_BYTES", "8000000"))
LANGUAGE = os.environ.get("ESPEECH_LANGUAGE", "en-US")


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
        app.logger.info("Transcription: %s", transcription)
        return jsonify({"transcription": transcription}), 200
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
