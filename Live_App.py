import os
import json
import mimetypes
import pandas as pd
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from src.config import ARTIFACTS_DIR, PLOTS_DIR, LABEL_NAMES
from src.inference import NewsMarketPredictor

# Lazy loaded predictor
predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = NewsMarketPredictor()
    return predictor

class PredictionServerHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.serve_index()
        elif path.startswith("/plots/"):
            filename = path.replace("/plots/", "")
            file_path = os.path.join(PLOTS_DIR, filename)
            self.serve_static_file(file_path)
        elif path == "/api/leaderboard":
            self.serve_leaderboard()
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            content_length = int(self.headers.get('Content-Length', 0))
            post_body = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_body.decode('utf-8'))
                title = data.get("title", "").strip()
                summary = data.get("summary", "").strip()

                if not title:
                    self.send_json_response({"error": "Please provide a financial news title."}, status=400)
                    return

                p = get_predictor()
                result = p.predict(title=title, summary=summary)
                self.send_json_response(result, status=200)
            except Exception as e:
                self.send_json_response({"error": str(e)}, status=500)
        else:
            self.send_error(404, "Not Found")

    def serve_index(self):
        template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
        if not os.path.exists(template_path):
            self.send_error(404, "Template not found")
            return

        with open(template_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content.encode('utf-8'))))
        self.end_headers()
        self.wfile.write(content.encode('utf-8'))

    def serve_static_file(self, file_path):
        if not os.path.exists(file_path):
            self.send_error(404, "File not found")
            return

        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type is None:
            mime_type = "application/octet-stream"

        with open(file_path, "rb") as f:
            data = f.read()

        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def serve_leaderboard(self):
        leaderboard_path = os.path.join(ARTIFACTS_DIR, "model_leaderboard.csv")
        if os.path.exists(leaderboard_path):
            df_lead = pd.read_csv(leaderboard_path)
            self.send_json_response(df_lead.to_dict(orient="records"))
        else:
            self.send_json_response([])

    def send_json_response(self, data, status=200):
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Clean formatted logging
        print(f"[HTTP] {self.address_string()} - {format % args}")

def run_server(port=5000):
    server_address = ('', port)
    httpd = ThreadingHTTPServer(server_address, PredictionServerHandler)
    print(f"\n==========================================================================")
    print(f"  SPY MARKET PULSE DASHBOARD ACTIVE AT: http://localhost:{port}")
    print(f"==========================================================================")
    print(f"[+] Open http://localhost:{port} in your browser to test live news predictions.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Server shutting down.")
        httpd.server_close()

if __name__ == "__main__":
    run_server(port=5000)
