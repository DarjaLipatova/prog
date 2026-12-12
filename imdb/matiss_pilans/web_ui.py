"""Serve the trained sentiment model and report on localhost."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from webbrowser import open_new_tab

import joblib
import numpy as np

from preprocessing import clean  # Resolves models saved by the original sentiment.py CLI.
from report import FIGURES

HERE = Path(__file__).resolve().parent
MAX_TEXT = 12_000
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def predict(model, text):
    vectorizer, classifier = (step for _, step in model.steps)
    observation = vectorizer.transform([text])
    positive = float(classifier.predict_proba(observation)[0, 1])
    coefficients = (classifier.coef_[0] if hasattr(classifier, "coef_")
                    else np.diff(classifier.feature_log_prob_, axis=0)[0])
    names = vectorizer.get_feature_names_out()
    terms = [(str(names[index]), float(value * coefficients[index]))
             for index, value in zip(observation.indices, observation.data)]
    terms.sort(key=lambda item: abs(item[1]), reverse=True)
    return {"positive": positive, "signals": terms[:6]}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def reply(self, status, data):
        self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        route = urlsplit(self.path).path
        if route in ASSETS:
            name, content_type = ASSETS[route]
            source = HERE / "web" / name
        elif route in self.server.report_assets:
            name, content_type = self.server.report_assets[route]
            source = self.server.report / name
        else:
            self.send_error(404)
            return
        try:
            data = source.read_bytes()
        except OSError:
            self.send_error(404)
        else:
            self.respond(200, data, content_type)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "Nepieciešams JSON pieprasījums."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_TEXT * 12 + 64:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            text = body.get("review") if isinstance(body, dict) else None
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
                raise ValueError
        except (ValueError, UnicodeError):
            self.reply(400, {"error": "Ievadi atsauksmi ar 1–12 000 rakstzīmēm."})
            return
        self.reply(200, predict(self.server.model, text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE / "model.joblib")
    parser.add_argument("--report", type=Path, default=HERE / "report")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.exit(1, "Vispirms uztrenē modeli ar sentiment.py.\n")
    model = joblib.load(args.model)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        server.report = args.report
        server.report_assets = {"/report/": ("report.html", "text/html; charset=utf-8")}
        server.report_assets.update({f"/report/{name}": (name, "image/svg+xml" if name.endswith(".svg") else "image/png")
                                     for name, _, _ in FIGURES})
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            open_new_tab(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
