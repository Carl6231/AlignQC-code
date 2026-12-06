import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

spec = importlib.util.spec_from_file_location("validation_download", Path(__file__).resolve().parents[1] / "analysis/get_validation_data.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class ValidationDownloadTests(unittest.TestCase):
    def test_parallel_download_retries_connection_failure_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "input.bin"
            response = MagicMock(status_code=206, headers={"Content-Range": "bytes 0-4/5"}, content=b"abcde")
            response.__enter__.return_value = response
            with patch.object(fetch.requests, "get", side_effect=[fetch.requests.ConnectionError("closed"), response]) as request:
                with patch.object(fetch.time, "sleep"):
                    fetch.download("https://example.org/public-input", target, 5, workers=2, chunk_bytes=5)
                self.assertEqual(request.call_count, 2)
            self.assertEqual(target.read_bytes(), b"abcde")

    def test_parallel_ranges_resume_in_order_and_reject_short_bodies(self):
        source = b"abcdefghijk"
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "input.bin"
            partial = target.with_name(target.name+".part")
            partial.write_bytes(source[:3])

            def response_for_range(url, headers, timeout):
                start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
                response = MagicMock(status_code=206,
                                     headers={"Content-Range": f"bytes {start}-{end}/{len(source)}"},
                                     content=source[start:end+1])
                response.__enter__.return_value = response
                return response

            with patch.object(fetch.requests, "get", side_effect=response_for_range):
                fetch.download("https://example.org/public-input", target, len(source), workers=2, chunk_bytes=3)
            self.assertEqual(target.read_bytes(), source)
            self.assertFalse(partial.exists())

            other = Path(d) / "short.bin"
            short = MagicMock(status_code=206, headers={"Content-Range": "bytes 0-2/11"}, content=b"ab")
            short.__enter__.return_value = short
            with patch.object(fetch.requests, "get", return_value=short), self.assertRaisesRegex(ValueError, "incomplete bounded"):
                fetch.download("https://example.org/public-input", other, len(source), workers=2, chunk_bytes=3)
            self.assertFalse(other.exists())
            self.assertEqual(other.with_name(other.name+".part").read_bytes(), b"")

    def test_wrong_range_total_leaves_partial_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "input.bin"
            partial = target.with_name("input.bin.part")
            partial.write_bytes(b"abc")
            response = MagicMock(status_code=206, headers={"Content-Range": "bytes 3-5/6"})
            response.__enter__.return_value = response
            with patch.object(fetch.requests, "get", return_value=response):
                with self.assertRaisesRegex(ValueError, "honor"):
                    fetch.download("https://example.org/public-input", target, 5)
            self.assertEqual(partial.read_bytes(), b"abc")
            self.assertFalse(target.exists())

    def test_public_url_requires_valid_metadata_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "input.bin"
            target.write_bytes(b"saved")
            for headers in ({}, {"Content-Length": "0"}, {"Content-Length": "bad"}, {"Content-Length": "6"}):
                with self.subTest(headers=headers), patch.object(fetch.requests, "head", return_value=MagicMock(headers=headers)):
                    with patch.object(fetch.requests, "get") as request, self.assertRaises(ValueError):
                        fetch.download_url("https://example.org/public-input", target)
                    request.assert_not_called()
                self.assertEqual(target.read_bytes(), b"saved")
            with patch.object(fetch.requests, "head", return_value=MagicMock(headers={"Content-Length": "5"})):
                with patch.object(fetch.requests, "get") as request:
                    fetch.download_url("https://example.org/public-input", target)
                    request.assert_not_called()

    def test_ignored_range_does_not_corrupt_or_replace_partial_input(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "input.bin"
            partial = Path(d) / "input.bin.part"
            partial.write_bytes(b"abc")
            response = MagicMock(status_code=200, headers={})
            response.__enter__.return_value = response
            with patch.object(fetch.requests, "get", return_value=response):
                with self.assertRaisesRegex(ValueError, "honor"):
                    fetch.download("https://example.org/public-input", target, 5)
            self.assertEqual(partial.read_bytes(), b"abc")
            self.assertFalse(target.exists())

    def test_matching_range_finishes_then_reuses_complete_file_without_network(self):
        for prefix in (b"", b"abc"):
            with self.subTest(offset=len(prefix)), tempfile.TemporaryDirectory() as d:
                target = Path(d) / "input.bin"
                target.with_name("input.bin.part").write_bytes(prefix)
                response = MagicMock(status_code=206 if prefix else 200,
                                     headers={"Content-Range": "bytes 3-4/5"} if prefix else {})
                response.__enter__.return_value = response
                response.iter_content.return_value = [b"abcde"[len(prefix):]]
                with patch.object(fetch.requests, "get", return_value=response) as request:
                    fetch.download("https://example.org/public-input", target, 5)
                    fetch.download("https://example.org/public-input", target, 5)
                    request.assert_called_once()
                    self.assertEqual(request.call_args.kwargs["headers"],
                                     {"Range": "bytes=3-", "Accept-Encoding": "identity"} if prefix
                                     else {"Accept-Encoding": "identity"})
                self.assertEqual(target.read_bytes(), b"abcde")
                self.assertFalse(target.with_name("input.bin.part").exists())


if __name__ == "__main__":
    unittest.main()
