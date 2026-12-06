from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import cv2, numpy as np, fitz, io, zipfile, os

app = FastAPI(title="EXAM CLEANER V2")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

def inpaint_image(image_bytes: bytes, mask_bytes: bytes) -> bytes:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    mask = Image.open(io.BytesIO(mask_bytes)).convert("L").resize(image.size)
    arr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    m = np.array(mask)
    _, m = cv2.threshold(m, 20, 255, cv2.THRESH_BINARY)
    selected_ratio = float(np.count_nonzero(m)) / float(m.size)
    if selected_ratio == 0:
        raise ValueError("ยังไม่ได้เลือกพื้นที่บนตัวอย่าง กรุณาระบายเฉพาะบริเวณที่ต้องการแก้ไข")
    if selected_ratio > 0.75:
        raise ValueError("พื้นที่ที่เลือกครอบคลุมเกิน 75% ของหน้า กรุณาล้างพื้นที่แล้วเลือกเฉพาะจุดที่ต้องการ")
    # Inpainting fills only the user-marked region; radius is tuned for document scans.
    result = cv2.inpaint(arr, m, 5, cv2.INPAINT_TELEA)
    out = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return buf.getvalue()

@app.post("/process")
async def process(file: UploadFile = File(...), mask: UploadFile = File(...), authorized: str = Form(...)):
    if authorized != "yes":
        raise HTTPException(400, "Please confirm you own or are authorized to edit this document.")
    name = file.filename or "document"
    raw = await file.read()
    mask_raw = await mask.read()
    try:
        if name.lower().endswith(".pdf"):
            doc = fitz.open(stream=raw, filetype="pdf")
            outdoc = fitz.open()
            for page in doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                img_buf = io.BytesIO()
                page_img.save(img_buf, format="PNG")
                cleaned = inpaint_image(img_buf.getvalue(), mask_raw)
                p = outdoc.new_page(width=page.rect.width, height=page.rect.height)
                p.insert_image(p.rect, stream=cleaned)
            out = io.BytesIO(outdoc.tobytes(deflate=True))
            out.seek(0)
            outdoc.close(); doc.close()
            return StreamingResponse(out, media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="cleaned_document.pdf"'})
        else:
            cleaned = inpaint_image(raw, mask_raw)
            return StreamingResponse(io.BytesIO(cleaned), media_type="image/png",
                headers={"Content-Disposition": 'attachment; filename="cleaned_image.png"'})
    except Exception as e:
        raise HTTPException(400, f"Could not process file: {e}")

@app.post("/batch")
async def batch(files: list[UploadFile] = File(...), mask: UploadFile = File(...), authorized: str = Form(...)):
    if authorized != "yes":
        raise HTTPException(400, "Please confirm you own or are authorized to edit these documents.")
    mask_raw = await mask.read()
    mem = io.BytesIO()
    try:
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                raw = await f.read()
                name = f.filename or "document"
                if name.lower().endswith(".pdf"):
                    doc = fitz.open(stream=raw, filetype="pdf")
                    outdoc = fitz.open()
                    for page in doc:
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        b = io.BytesIO(); im.save(b, format="PNG")
                        cleaned = inpaint_image(b.getvalue(), mask_raw)
                        p = outdoc.new_page(width=page.rect.width, height=page.rect.height)
                        p.insert_image(p.rect, stream=cleaned)
                    z.writestr(name.rsplit(".",1)[0] + "_cleaned.pdf", outdoc.tobytes(deflate=True))
                    doc.close(); outdoc.close()
                else:
                    z.writestr(name.rsplit(".",1)[0] + "_cleaned.png", inpaint_image(raw, mask_raw))
        mem.seek(0)
        return StreamingResponse(mem, media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="exam_cleaner_results.zip"'})
    except Exception as e:
        raise HTTPException(400, f"Batch processing failed: {e}")