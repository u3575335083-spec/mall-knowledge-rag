"""Offline contract checks. MinerU/VLM responses use in-memory fixtures."""
import base64
import io
import json
import os
from importlib.util import find_spec
import unittest
from contextlib import contextmanager
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED


def archive(files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buffer.getvalue()


@unittest.skipUnless(all(find_spec(x) for x in ("PIL", "pypdf", "httpx")),
                     "Install Pillow, pypdf and httpx for PDF integration fixtures")
class Ingestion(unittest.TestCase):
    def test_local_weights_take_priority_over_remote_endpoint(self):
        from .pdf_ingest import describe_image
        with patch.dict(os.environ, VLM_LOCAL_PATH="models/example", VLM_BASE_URL="https://example.org"), \
                patch("mall.local_vision.caption", return_value="on device") as call, \
                patch("mall.pdf_ingest._request", side_effect=AssertionError("external request")):
            self.assertEqual(describe_image("sample"), "on device")
            call.assert_called_once_with("sample")

    def test_local_caption_rejects_non_image_before_loading_weights(self):
        from .local_vision import caption
        with patch("mall.local_vision._load", side_effect=AssertionError("loaded weights")):
            with self.assertRaises(ValueError):
                caption("data:text/html;base64,AAAA")

    @classmethod
    def setUpClass(cls):
        from . import pdf_ingest
        from .pdf_demo import sample
        cls.pdf, cls.png = sample()
        cls.module = pdf_ingest

    def setUp(self):
        from .pdf_demo import Inspect
        self.inspect = Inspect()
        env = patch.dict(os.environ, MINERU_URL="", MINERU_API="v1", VLM_MODEL="",
                         VLM_BASE_URL="", VLM_LOCAL_PATH="", VLM_API_KEY="")
        env.start()
        self.addCleanup(env.stop)

    def parse(self, data=None):
        from .connectors import parse_pdf
        return parse_pdf(self.pdf if data is None else data, self.inspect, self.inspect)

    def test_text_without_remote(self):
        from .connectors import chunks
        with patch.object(self.module, "_request", side_effect=AssertionError):
            body = self.parse()
        self.assertIn("出示购物小票", body)
        self.assertNotIn("2 HOURS FREE", body)
        self.assertEqual(chunks("guide.pdf", body)[0].source, "guide.pdf")

    def test_local_xobject_path(self):
        from .connectors import chunks
        os.environ["VLM_LOCAL_PATH"] = "no-download"
        with patch.object(self.module, "_request", side_effect=AssertionError), \
             patch("mall.pdf_demo.describe_image", return_value="ZONE B 2 HOURS FREE") as caption:
            text = self.parse()
        self.assertEqual(self.inspect.kinds, ["image/png"])
        self.assertEqual(self.inspect.captions, ["ZONE B 2 HOURS FREE"])
        caption.assert_called_once()
        self.assertTrue(caption.call_args.args[0].startswith("data:image/png;base64,"))
        self.assertIn("第 1 页", text)
        self.assertIn("出示购物小票", text)
        self.assertTrue(any("2 HOURS FREE" in p.text for p in chunks("parking.pdf", text)))

    def test_local_preflight_before_extracting(self):
        os.environ["VLM_LOCAL_PATH"] = "no-download"
        with patch.object(self.module, "_merge", side_effect=AssertionError):
            for limit, number in [("MAX_IMAGES", 0), ("MAX_PIXELS", 100)]:
                with patch.object(self.module, limit, number), self.assertRaises(ValueError):
                    self.parse()
        self.assertEqual(self.inspect.kinds, [])
        self.assertEqual(self.inspect.captions, [])

    def test_local_pdf_with_only_an_image(self):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import DecodedStreamObject, NameObject
        pdf = PdfReader(io.BytesIO(self.pdf))
        writer = PdfWriter()
        page = writer.add_page(pdf.pages[0])
        content = DecodedStreamObject()
        content.set_data(b"q 504 0 0 230 54 356 cm /Sign Do Q")
        page[NameObject("/Contents")] = writer._add_object(content)
        data = io.BytesIO()
        writer.write(data)
        with self.assertRaises(ValueError):
            self.parse(data.getvalue())
        os.environ["VLM_LOCAL_PATH"] = "no-download"
        with patch("mall.pdf_demo.describe_image", return_value="ZONE B"):
            text = self.parse(data.getvalue())
        self.assertIn("ZONE B", text)
        self.assertNotIn("出示购物小票", text)

    def test_local_cli_strict(self):
        from contextlib import redirect_stdout
        from . import pdf_demo
        os.environ.update(VLM_LOCAL_PATH="no-download", MINERU_URL="http://example.invalid")
        output = io.StringIO()
        with patch("sys.argv", ["mall.pdf_demo", "--vision", "--require-image"]), \
             patch.object(self.module, "_request", side_effect=AssertionError), \
             patch.object(pdf_demo, "describe_image", return_value="ZONE B"), \
             redirect_stdout(output):
            pdf_demo.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["parser"], "pypdf")
        self.assertEqual(result["vision"], "local")
        self.assertEqual(result["images_detected"], ["image/png"])
        self.assertIn("ZONE B", result["text"])

    def test_remote_is_not_contacted_for_bad_files(self):
        from pypdf import PdfWriter
        os.environ["MINERU_URL"] = "http://localhost:8003"
        for pages, encrypted in [(41, False), (1, True)]:
            writer = PdfWriter()
            for _ in range(pages):
                writer.add_blank_page(300, 300)
            if encrypted:
                writer.encrypt("synthetic")
            data = io.BytesIO()
            writer.write(data)
            with patch.object(self.module, "_request", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    self.parse(data.getvalue())
        with self.assertRaises(ValueError):
            self.parse(b"not a PDF")

    def test_async_zip_and_vision(self):
        os.environ.update(MINERU_URL="http://localhost:8003", VLM_MODEL="vision",
                          VLM_BASE_URL="http://localhost:8890/v1", OPENAI_API_KEY="never-forward")
        urls = []
        payload = archive({"document.md": "停车\n![](images/fig.png)", "images/fig.png": self.png})
        def request(url, *args, **kwargs):
            urls.append(url)
            if len(urls) == 1:
                self.assertIn("file", kwargs["files"])
                self.request_id = kwargs["data"]["request_id"]
                return 202, json.dumps(dict(status="running", request_id=self.request_id,
                                            result_url="https://example.invalid")).encode()
            if len(urls) == 2:
                self.assertTrue(url.endswith("/" + self.request_id))
                return 200, json.dumps(dict(status="completed", request_id=self.request_id)).encode()
            if len(urls) == 3:
                self.assertEqual(url, urls[1] + "/result")
                return 200, payload
            self.assertNotIn("Authorization", kwargs["headers"])
            self.assertEqual(url, "http://localhost:8890/v1/chat/completions")
            content = kwargs["json"]["messages"][0]["content"]
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            return 200, b'{"choices":[{"message":{"content":[{"type":"text","text":"2 HOURS"}]}}]}'

        with patch.object(self.module, "_request", side_effect=request), patch("time.sleep"):
            text = self.parse()
        self.assertIn("2 HOURS", text)
        self.assertNotIn("images/", text)
        self.assertEqual(self.inspect.kinds, ["image/png"])
        self.assertEqual(len(urls), 4)

    def test_legacy_request(self):
        os.environ.update(MINERU_URL="http://localhost:8080", MINERU_API="legacy")
        image = "data:image/png;base64," + base64.b64encode(self.png).decode()
        result = {"md_content": '<img src="images/a.png">', "images": {"a.png": image}}
        response = json.dumps({"results": {"input": result}}).encode()
        with patch.object(self.module, "_request", return_value=(200, response)) as request:
            self.assertIn("图像", self.parse())
            self.assertIn("files", request.call_args.kwargs["files"])
        self.assertEqual(self.inspect.kinds, ["image/png"])

    def test_invalid_archive(self):
        for data in [b"oops", archive({"guide.md": "1", "../evil": "x"}),
                     archive({"guide.md": "a", "duplicate.md": "b"}),
                     archive({"guide.md": "x" * 20001}),
                     archive({"guide.md": "x", **{f"images/{i}.png": b"!" for i in range(21)}})]:
            with self.assertRaises(ValueError):
                self.module._zip(data)

    def test_bad_images_never_archived(self):
        for images in [{"a.png": self.png, "b.jpg": b"not-a-jpg"}, {"a.png": b""}, {}]:
            with self.assertRaises(ValueError):
                self.module._merge("![](images/a.png)", images, self.inspect, self.inspect)
        with patch.object(self.module, "MAX_PIXELS", 50), self.assertRaises(ValueError):
            self.module._clean_image(self.png)
        self.assertFalse(self.inspect.kinds)

    def test_truncated_output_and_bad_status(self):
        os.environ.update(VLM_MODEL="vision", VLM_BASE_URL="http://localhost:8000/v1")
        for reply in [b"oops", b"{}", b'{"choices":[{"finish_reason":"length"}]}']:
            with patch.object(self.module, "_request", return_value=(200, reply)), self.assertRaises(ValueError):
                self.module.describe_image("unused")
        with patch.object(self.module, "_request", return_value=(202, b'{"request_id":"wrong"}')):
            with self.assertRaises(ValueError):
                self.module._remote("http://localhost:8003", self.pdf)

    def test_bounded_http(self):
        import httpx
        from time import monotonic
        for status, headers in [(200, {}), (302, {}), (200, {"Content-Length": "1000000"})]:
            @contextmanager
            def stream(*args, **kwargs):
                self.assertFalse(kwargs["follow_redirects"])
                yield httpx.Response(status, headers=headers, stream=httpx.ByteStream(b"too large"))
            with patch.object(httpx, "stream", stream), self.assertRaises(ValueError):
                self.module._request("http://localhost", monotonic() + 10, limit=5)


if __name__ == "__main__":
    unittest.main()
