"""
CodeMind AI - serveur du frontend (separe du backend).

Sert l'interface web (index.html, styles.css, app.js) ; l'interface
appelle ensuite l'API FastAPI (par defaut http://localhost:8000).

Lancer :
    python frontend/app.py                 -> http://localhost:8501
    python frontend/app.py --port 8502
    python frontend/app.py --api http://localhost:8001

Aucune dependance : seulement la bibliotheque standard de Python.
"""
import argparse
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
# Seuls ces fichiers sont servis (pas app.py ni le reste du dossier)
PUBLIC_FILES = {"/", "/index.html", "/styles.css", "/app.js", "/config.js"}


class FrontendHandler(SimpleHTTPRequestHandler):
    api_url = "http://localhost:8000"

    def do_GET(self):
        path = self.path.split("?", 1)[0]

        if path == "/config.js":
            # URL de l'API choisie au lancement, lue par app.js
            body = f'window.CODEMIND_API_URL = "{self.api_url}";\n'.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path not in PUBLIC_FILES:
            self.send_error(404, "Not found")
            return
        super().do_GET()

    def end_headers(self):
        # Toujours la derniere version de l'interface pendant le developpement
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    if "streamlit" in sys.modules:
        # Lance par erreur avec "streamlit run" : ce n'est plus une app Streamlit
        import streamlit as st
        st.error("Ce frontend n'est plus une app Streamlit. Arrete Streamlit (Ctrl+C) "
                 "puis lance : python frontend/app.py  ->  http://localhost:8501")
        return

    parser = argparse.ArgumentParser(description="Frontend CodeMind AI")
    parser.add_argument("--port", type=int, default=int(os.getenv("CODEMIND_FRONTEND_PORT", 8501)))
    parser.add_argument("--api", default=os.getenv("CODEMIND_API_URL", "http://localhost:8000"))
    args = parser.parse_args()

    FrontendHandler.api_url = args.api.rstrip("/")
    handler = partial(FrontendHandler, directory=str(FRONTEND_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)

    print(f"CodeMind frontend : http://localhost:{args.port}  (API : {FrontendHandler.api_url})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
