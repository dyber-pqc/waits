"""A run-wide stop flag. The server sets it; long loops check it."""
import threading

CANCEL = threading.Event()


class Cancelled(Exception):
    """The user pressed Stop."""


def check_cancel():
    if CANCEL.is_set():
        raise Cancelled("Stopped")
