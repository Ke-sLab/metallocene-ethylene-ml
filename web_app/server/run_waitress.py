"""Local Windows WSGI service; use start_platform.py for web + worker."""
import os
from waitress import serve
from app import app
from catalyst_platform.compat import replace_inf_with_nan

if __name__ == "__main__":
    serve(app, host=os.getenv("WEB_HOST","0.0.0.0"), port=int(os.getenv("WEB_PORT","5000")), threads=int(os.getenv("WEB_THREADS","8")))
