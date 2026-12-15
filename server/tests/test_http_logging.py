"""The HTTP server's journal lines: no access noise for polls, and no traceback for client disconnects.

    python3 server/tests/test_http_logging.py
"""
import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import solo_server  # noqa: E402


class SilentReader:
    """A keep-alive socket the client just closed."""

    def readline(self, size=-1):
        raise ConnectionResetError(104, "Connection reset by peer")


class BrokenReader:
    """An unexpected failure while reading a request."""

    def readline(self, size=-1):
        raise RuntimeError("unexpected read failure")


class Logging(unittest.TestCase):
    def test_polling_paths_have_no_access_line(self):
        h = solo_server.Handler.__new__(solo_server.Handler)
        h.path = "/v1/models"
        h.requestline = "GET /v1/models HTTP/1.1"
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            h.log_request(200, "-")
            h.path = "/health"
            h.requestline = "GET /health HTTP/1.1"
            h.log_request(200, "-")
        self.assertEqual(out.getvalue(), "")

    def test_other_paths_keep_their_access_line(self):
        h = solo_server.Handler.__new__(solo_server.Handler)
        h.path = "/v1/chat/completions"
        h.requestline = "POST /v1/chat/completions HTTP/1.1"
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            h.log_request(200, "-")
        self.assertIn("POST /v1/chat/completions", out.getvalue())

    def test_an_idle_keep_alive_reset_is_not_an_error(self):
        h = solo_server.Handler.__new__(solo_server.Handler)
        h.rfile = SilentReader()
        h.close_connection = False
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            h.handle_one_request()
        self.assertTrue(h.close_connection)
        self.assertEqual(out.getvalue(), "")

    def test_an_unexpected_read_error_is_not_swallowed(self):
        h = solo_server.Handler.__new__(solo_server.Handler)
        h.rfile = BrokenReader()
        h.close_connection = False
        with self.assertRaises(RuntimeError):
            h.handle_one_request()

    def test_handle_error_hides_a_client_reset_but_reports_real_errors(self):
        server = solo_server.Server.__new__(solo_server.Server)
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            try:
                raise ConnectionResetError(104, "Connection reset by peer")
            except ConnectionResetError:
                server.handle_error(None, ("172.18.0.2", 38744))
        self.assertEqual(out.getvalue(), "")

        with contextlib.redirect_stderr(out):
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                server.handle_error(None, ("172.18.0.2", 38744))
        self.assertIn("solo: error serving", out.getvalue())
        self.assertIn("RuntimeError: boom", out.getvalue())


if __name__ == "__main__":
    unittest.main()
