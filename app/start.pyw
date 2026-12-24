"""Windowed launch with a visible diagnostic if a local dependency is missing."""
import ctypes
import sys

try:
    from studio import Studio, application
    app = application()
    window = Studio()
    window.show()
    sys.exit(app.exec())
except Exception as exc:
    ctypes.windll.user32.MessageBoxW(None, f"Unable to start Lens Generator.\n\n{exc}\n\n"
                                     "See DEPENDENCIES.md in the project folder.",
                                     "Lens Generator", 0x10)
