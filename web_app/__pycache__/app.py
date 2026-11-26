"""WSGI entrypoint: gunicorn app:app; application code in catalyst_platform/."""
from catalyst_platform.compat import replace_inf_with_nan
from catalyst_platform import create_app
app = create_app()
if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000,debug=False)
