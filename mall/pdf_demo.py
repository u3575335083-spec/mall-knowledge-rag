"""Generate a synthetic document and check the actual PDF ingestion path."""
import argparse
import json
import os
from io import BytesIO
from pathlib import Path

from .connectors import chunks, parse_pdf
from .pdf_ingest import describe_image


def sample():
    """One text layer and one independent raster sign. No fonts or files downloaded."""
    from PIL import Image, ImageDraw, ImageFont
    from pypdf import PdfWriter
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                               NameObject, NumberObject, TextStringObject)

    image = Image.new("RGB", (840, 384), "#12556a")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 24, 816, 360), radius=22, outline="white", width=5)
    draw.text((62, 56), "PARKING  /  ZONE B", font=ImageFont.load_default(size=52), fill="white")
    draw.text((56, 134), "2 HOURS FREE", font=ImageFont.load_default(size=96), fill="#d9ffa2")
    draw.text((62, 274), "Show your receipt at exit", font=ImageFont.load_default(size=40), fill="white")
    output = BytesIO()
    image.save(output, "PNG")

    n = NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    xobject = DecodedStreamObject()
    xobject.set_data(image.tobytes())
    xobject.update({n("/Type"): n("/XObject"), n("/Subtype"): n("/Image"),
                    n("/Width"): NumberObject(image.width), n("/Height"): NumberObject(image.height),
                    n("/ColorSpace"): n("/DeviceRGB"), n("/BitsPerComponent"): NumberObject(8)})
    latin = DictionaryObject({n("/Type"): n("/Font"), n("/Subtype"): n("/Type1"),
                              n("/BaseFont"): n("/Helvetica-Bold")})
    cjk = DictionaryObject({n("/Type"): n("/Font"), n("/Subtype"): n("/Type0"),
                            n("/BaseFont"): n("/STSong-Light"), n("/Encoding"): n("/UniGB-UCS2-H"),
                            n("/DescendantFonts"): ArrayObject([DictionaryObject({
                                n("/Type"): n("/Font"), n("/Subtype"): n("/CIDFontType0"),
                                n("/BaseFont"): n("/STSong-Light"),
                                n("/CIDSystemInfo"): DictionaryObject({
                                    n("/Registry"): TextStringObject("Adobe"),
                                    n("/Ordering"): TextStringObject("GB1"),
                                    n("/Supplement"): NumberObject(4)})})])})
    page[n("/Resources")] = DictionaryObject({
        n("/Font"): DictionaryObject({n("/L"): latin, n("/C"): cjk}),
        n("/XObject"): DictionaryObject({n("/Sign"): writer._add_object(xobject.flate_encode())})})
    line = "星光商城停车规则。顾客离场时需出示购物小票。"
    text = line.encode("utf-16-be").hex()
    content = DecodedStreamObject()
    content.set_data((
        "0.07 0.33 0.42 rg BT /L 13 Tf 54 726 Td (MALL GUIDE    /    SAMPLE 01) Tj ET\n"
        f"BT /C 19 Tf 54 666 Td <{text}> Tj ET\n"
        "q 504 0 0 230 54 356 cm /Sign Do Q\n"
        "BT /L 12 Tf 54 320 Td (Figure 1. Parking sign at the exit.) Tj ET\n"
    ).encode("ascii"))
    page[n("/Contents")] = writer._add_object(content)
    pdf = BytesIO()
    writer.write(pdf)
    return pdf.getvalue(), output.getvalue()


class Inspect:
    def __init__(self):
        self.kinds = []
        self.captions = []

    def store(self, image, kind):
        self.kinds.append(kind)

    def describe(self, data_url):
        caption = describe_image(data_url)
        self.captions.append(caption)
        return caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Save PDF and sign under a new directory")
    parser.add_argument("--mineru", action="store_true", help="Send synthetic PDF to MINERU_URL")
    parser.add_argument("--vision", action="store_true", help="Send sign and detected images to VLM")
    parser.add_argument("--require-image", action="store_true", help="Fail if no figure is returned")
    args = parser.parse_args()
    if args.mineru or args.vision:
        from dotenv import load_dotenv
        load_dotenv()
    if args.mineru and not os.getenv("MINERU_URL", "").strip():
        parser.error("Set MINERU_URL first.")
    local = args.vision and bool(os.getenv("VLM_LOCAL_PATH", "").strip())
    if args.require_image and not (args.mineru or local):
        parser.error("--require-image needs --mineru or --vision with VLM_LOCAL_PATH")
    if args.vision and not (local or os.getenv("VLM_MODEL")):
        parser.error("Set VLM_LOCAL_PATH, or VLM_MODEL and a compatible endpoint.")
    if not args.mineru:
        os.environ.pop("MINERU_URL", None)
    if not args.vision:
        os.environ.pop("VLM_MODEL", None)
        os.environ.pop("VLM_LOCAL_PATH", None)
    data, png = sample()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "parking.pdf").write_bytes(data)
        (args.output_dir / "sign.png").write_bytes(png)
    inspect = Inspect()
    text = parse_pdf(data, inspect, inspect)
    if not args.mineru and "出示购物小票" not in text:
        raise RuntimeError("Missing original PDF text")
    if args.vision and not inspect.captions and (args.mineru or not local):
        # An OCR engine may turn the graphic into plain text. Test the VLM directly.
        import base64
        inspect.describe("data:image/png;base64," + base64.b64encode(png).decode("ascii"))
    print(json.dumps({"parser": os.getenv("MINERU_API", "v1") if args.mineru else "pypdf",
                      "vision": "local" if local else "endpoint" if args.vision else "disabled",
                      "pdf_bytes": len(data), "images_detected": inspect.kinds,
                      "vlm_captions": inspect.captions, "chunks": len(chunks("parking.pdf", text)),
                      "text": text[:800]}, indent=2, ensure_ascii=False))
    if args.require_image and not inspect.kinds:
        raise RuntimeError("The parser returned no separate image for this layout")


if __name__ == "__main__":
    main()
