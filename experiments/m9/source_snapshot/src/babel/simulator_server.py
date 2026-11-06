"""Loopback-only static simulator + bounded sessions + resumable SSE (stdlib HTTP)."""
import argparse
import atexit
import json
import multiprocessing as mp
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from babel.simulator import write_json
from babel.simulator_live import train_session, validate_config


class Sessions:
    def __init__(self, root):
        self.root = Path(root)
        self.jobs = {}
        self.lock = threading.Lock()
        self.context = mp.get_context('spawn')

    def start(self, config):
        config = validate_config(config)
        with self.lock:
            if any(job['process'].is_alive() for job in self.jobs.values()):
                raise RuntimeError('One training session at a time. Stop the active session first.')
            # Bound in-memory process handles; retained disk artifacts are never deleted.
            for key, job in list(self.jobs.items()):
                if not job['process'].is_alive():
                    job['process'].join(); job['process'].close(); del self.jobs[key]
            session = 'live-'+uuid.uuid4().hex[:12]
            folder = self.root/session; folder.mkdir(parents=True, exist_ok=False)
            (folder/'events.jsonl').touch()
            write_json(folder/'status.json', {'status': 'starting', 'updates_completed': 0})
            cancel = self.context.Event()
            process = self.context.Process(target=train_session, args=(folder, config, cancel))
            process.start()
            self.jobs[session] = {'process': process, 'cancel': cancel, 'folder': folder}
            return {'session_id': session, 'config': config, 'artifact_directory': str(folder)}

    def folder(self, session):
        if not session.startswith('live-') or len(session) != 17 or any(c not in '0123456789abcdef' for c in session[5:]):
            raise ValueError('Invalid session ID')
        path = self.root/session
        if not path.is_dir():
            raise FileNotFoundError('Session does not exist')
        return path

    def stop(self, session):
        self.folder(session)
        with self.lock:
            job = self.jobs.get(session)
            if job and job['process'].is_alive():
                job['cancel'].set(); job['process'].join(timeout=6)
                if job['process'].is_alive():
                    job['process'].terminate(); job['process'].join(timeout=2)
                    write_json(job['folder']/'status.json', {'status': 'terminated', 'note': 'Graceful stop exceeded six seconds.'})

    def close(self):
        for session in list(self.jobs):
            self.stop(session)
            self.jobs[session]['process'].close()
        self.jobs.clear()


def make_handler(sessions, directory, port, dev_origins=()):
    allowed = {f'http://127.0.0.1:{port}', f'http://localhost:{port}', *dev_origins}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def end_headers(self):
            origin = self.headers.get('Origin')
            if origin in allowed:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

        def valid_request(self):
            # Restrict DNS rebinding and cross-origin commands. No credentials needed or exposed.
            host = self.headers.get('Host')
            return host in {f'127.0.0.1:{port}', f'localhost:{port}'} and self.headers.get('Origin') in allowed | {None}

        def respond(self, code, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(code); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_OPTIONS(self):
            if not self.valid_request():
                self.respond(403, {'error': 'Only approved loopback origins are allowed'}); return
            self.send_response(204)
            self.send_header('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type,Last-Event-ID')
            self.end_headers()

        def do_POST(self):
            if not self.valid_request():
                self.respond(403, {'error': 'Only approved loopback origins are allowed'}); return
            try:
                if self.headers.get('Content-Type') != 'application/json':
                    raise ValueError('application/json is required')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Request must be 1–4096 bytes')
                data = json.loads(self.rfile.read(length))
                path = urlsplit(self.path).path
                if path == '/api/sessions':
                    self.respond(201, sessions.start(data))
                elif path.startswith('/api/sessions/') and path.endswith('/stop'):
                    session = path.split('/')[3]; sessions.stop(session)
                    self.respond(200, json.loads((sessions.folder(session)/'status.json').read_text()))
                else:
                    self.respond(404, {'error': 'Unknown endpoint'})
            except RuntimeError as exc:
                self.respond(409, {'error': str(exc)})
            except (ValueError, TypeError, FileNotFoundError) as exc:
                self.respond(400, {'error': str(exc)})

        def do_GET(self):
            if not self.valid_request():
                self.respond(403, {'error': 'Only approved loopback origins are allowed'}); return
            path = urlsplit(self.path).path
            if path == '/api/health':
                self.respond(200, {'mode': 'local_real_pytorch', 'max_updates': 500, 'max_seconds': 120, 'concurrent_sessions': 1}); return
            if path.startswith('/api/sessions/'):
                try:
                    folder = sessions.folder(path.split('/')[3])
                    if path.endswith('/events'):
                        self.stream(folder)
                    else:
                        self.respond(200, json.loads((folder/'status.json').read_text()))
                except (ValueError, FileNotFoundError) as exc:
                    self.respond(404, {'error': str(exc)})
                return
            super().do_GET()

        def stream(self, folder):
            try:
                last = int(self.headers.get('Last-Event-ID', '-1'))
            except ValueError:
                self.respond(400, {'error': 'Invalid Last-Event-ID'}); return
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('X-Accel-Buffering', 'no'); self.end_headers()
            try:
                with (folder/'events.jsonl').open() as stream:
                    index = 0
                    pending = ''
                    while True:
                        line = stream.readline()
                        if line:
                            pending += line
                            if not pending.endswith('\n'):
                                continue
                            if index > last:
                                self.wfile.write(f'id: {index}\nevent: episode\ndata: {pending.strip()}\n\n'.encode()); self.wfile.flush()
                            pending = ''
                            index += 1
                        else:
                            status = json.loads((folder/'status.json').read_text())
                            if status['status'] not in ('starting', 'running'):
                                self.wfile.write(f'event: finished\ndata: {json.dumps(status)}\n\n'.encode()); self.wfile.flush(); return
                            self.wfile.write(b': waiting\n\n'); self.wfile.flush(); time.sleep(.15)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--output', default='outputs/simulator')
    parser.add_argument('--frontend', default='observatory/dist')
    args = parser.parse_args()
    sessions = Sessions(Path(args.output).resolve())
    atexit.register(sessions.close)
    handler = make_handler(sessions, Path(args.frontend).resolve(), args.port,
                           ('http://127.0.0.1:4173', 'http://127.0.0.1:4174', 'http://127.0.0.1:5173'))
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    server.daemon_threads = True
    print(f'BABEL local simulator: http://127.0.0.1:{args.port}/?simulator=replay', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close(); sessions.close()


if __name__ == '__main__':
    main()
