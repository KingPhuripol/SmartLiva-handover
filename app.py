"""SmartLiva Web Application Entrypoint.

Starts the FastAPI server serving both API endpoints and React SPA frontend.
"""

import argparse
import getpass
import sys
from pathlib import Path

# The API package lives in backend/src
ROOT_DIR = Path(__file__).resolve().parent / "backend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn


def main() -> None:
    """Parse CLI arguments and launch the uvicorn web server."""
    parser = argparse.ArgumentParser(description="Start the SmartLiva Web Application & API Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host IP to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code changes")
    parser.add_argument("--pacs-port", type=int, metavar="PORT", help="Receive images from a PACS on this port. The AE title is SMARTLIVA")
    parser.add_argument("--pacs-from", default="", metavar="AE,AE", help="AE titles that may send images")
    parser.add_argument("--add-user", metavar="NAME", help="Add a user, or change a password. Once there is a user, everyone has to sign in")
    args = parser.parse_args()

    if args.add_user:
        from src.users import add_user

        password = getpass.getpass("Password: ")
        if password != getpass.getpass("Again: "):
            sys.exit("The two passwords are different.")
        try:
            add_user(args.add_user, password)
        except ValueError as err:
            sys.exit(str(err))
        print(f"{args.add_user} can sign in now.")
        return

    if args.pacs_port:
        from src import pacs

        allowed = [x.strip() for x in args.pacs_from.split(",") if x.strip()]
        if args.host not in ("127.0.0.1", "localhost") and not allowed:
            parser.error("Name the senders with --pacs-from when other computers can reach this one.")
        pacs.start(args.host, args.pacs_port, allowed)
        print(f"Receiving DICOM images as {pacs.AE_TITLE} on port {args.pacs_port}")

    print(f"SmartLiva: http://localhost:{args.port}")

    uvicorn.run("src.api.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
