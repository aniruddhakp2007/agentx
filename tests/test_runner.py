import unittest
from unittest.mock import patch

from client.runner import _open_viewer


class ViewerLaunchTests(unittest.TestCase):
    def test_opens_viewer_url(self):
        with patch("client.runner.webbrowser.open", return_value=True) as open_browser:
            _open_viewer("http://127.0.0.1:3000/")

        open_browser.assert_called_once_with("http://127.0.0.1:3000/")

    def test_reports_when_browser_cannot_open(self):
        with (
            patch("client.runner.webbrowser.open", return_value=False),
            patch("builtins.print") as print_message,
        ):
            _open_viewer("http://127.0.0.1:3000/")

        print_message.assert_called_once_with(
            "[viewer] Could not open a browser automatically; "
            "open http://127.0.0.1:3000/ manually."
        )

    def test_reports_browser_launch_error(self):
        with (
            patch(
                "client.runner.webbrowser.open",
                side_effect=OSError("browser unavailable"),
            ),
            patch("builtins.print") as print_message,
        ):
            _open_viewer("http://127.0.0.1:3000/")

        print_message.assert_called_once_with(
            "[viewer] Could not open a browser automatically "
            "(browser unavailable); open http://127.0.0.1:3000/ manually."
        )
