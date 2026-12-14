"""Loopback-only pocket explorer. No frontend runtime or internet access required."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from io import StringIO
import json

from .cli import csv_records, fasta
from .spectral import ATTENTION_MODEL, MLP_MODEL, explain, spectral_prediction


def start(predictor, spectral, initial_variant, port):
    page = files("rhomax2.pocket").joinpath("explorer.html").read_bytes()
    labels = {MLP_MODEL: "MLP", ATTENTION_MODEL: "Attention"}
    models = spectral["models"] if spectral is not None else {}
    choices = {name: labels[name] for name in labels if name in models}
    if initial_variant is not None and initial_variant not in choices:
        choices[initial_variant] = initial_variant

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, status, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.respond(page, 200, "text/html; charset=utf-8")
            elif self.path == "/settings":
                settings = dict(spectrum=bool(choices), spectral_variants=choices, default_variant=initial_variant)
                self.respond(json.dumps(settings).encode(), 200, "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < length < 400_000:
                    raise ValueError("Expected a JSON request under 400 KB")
                body = json.loads(self.rfile.read(length))
                variant = body.get("spectral_variant", initial_variant)
                fitted = None
                if variant is not None:
                    if variant not in choices:
                        raise ValueError("The selected spectral model is unavailable")
                    fitted = models[variant]
                value = body["input"]
                queries = list(csv_records(StringIO(value.lstrip("\ufeff")))) if body.get("format") == "csv" else list(fasta(value))
                if not 1 <= len(queries) <= 100 or any(len(sequence) > 5000 for _, sequence in queries):
                    raise ValueError("Provide 1–100 sequences, each at most 5,000 residues")
                rows = [dict(id=name, **predictor.predict(seq)) for name, seq in queries]
                result = {"rows": rows}
                if fitted is not None:
                    result.update(spectral_variant=variant, spectral_label=choices[variant])
                if body.get("mutation"):
                    if fitted is None or len(queries) != 1:
                        raise ValueError("Mutation comparison needs one sequence and a fitted spectral model")
                    result["mutation"] = explain(queries[0][1], body["mutation"], predictor, fitted,
                                                 wt_pocket=rows[0])
                    rows[0]["lambda_max_nm"] = result["mutation"]["wt"]["lambda_max_nm"]
                elif fitted is not None:
                    for row in rows:
                        prediction = spectral_prediction(row["sequence"], row, fitted, contributions=False)
                        row["lambda_max_nm"] = prediction["lambda_max_nm"]
                self.respond(json.dumps(result, allow_nan=False).encode(), 200, "application/json")
            except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OSError) as error:
                self.respond(json.dumps({"error": str(error)}).encode(), 400, "application/json")

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Retinal Pocket Explorer · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
