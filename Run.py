"""Entry point for flat layout: runs CLI if image path is given, else starts Flask web app."""

import os
import sys
from cli import main as cli_main
from web_app import app


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--web"):
        cli_main()
    else:
        port = int(os.environ.get("PORT", "5000"))
        app.run(host="0.0.0.0", port=port)
