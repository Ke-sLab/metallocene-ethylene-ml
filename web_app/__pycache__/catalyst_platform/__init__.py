"""Flask application factory for the catalyst screening platform."""

def create_app(test_config=None):
    from flask import Flask
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024  # XYZ text is capped at 2 MB in inputs.py
    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response
    if test_config:
        app.config.update(test_config)
    from .routes import bp
    app.register_blueprint(bp)
    return app
