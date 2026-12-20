import argparse
import os
import sys
import threading
import urllib.parse
import webbrowser

from .server import serve

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="brain", description="3D brain viewer for DSNA checkpoints (.pt) and snapshots (.npz)")
    ap.add_argument("file", nargs="?", help=".pt checkpoint or .npz snapshot to open")
    ap.add_argument("--port", type=int, default=0, help="default: any free port")
    ap.add_argument("--no-browser", action="store_true", help="just print the URL")
    a = ap.parse_args(argv)

    roots = [ROOT]
    if a.file:
        a.file = os.path.abspath(a.file)
        roots.append(os.path.dirname(a.file))
    srv, url, _ = serve(roots, a.port)
    if a.file:
        url += "?open=" + urllib.parse.quote(a.file)
    print(f"DSNA brain viewer: {url}")
    print("Close this window (or press Ctrl+C) to stop it.")
    if not a.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
