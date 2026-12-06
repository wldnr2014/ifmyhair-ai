"""Small dependency-light web UI for the hair-style prototype."""
import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from hairstyle_service import HairstyleService


MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000

PAGE = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>헤어핏 AI · 스타일 미리보기</title>
<style>
:root{--ink:#132033;--muted:#65758b;--teal:#0e9f92;--pale:#e8f6f4;--line:#dce4ee;--bg:#f5f8fc}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Arial,"Malgun Gothic",sans-serif}
header{padding:22px max(24px,calc((100vw - 1120px)/2));background:#0b1220;color:white;display:flex;align-items:center;justify-content:space-between}
.brand{font-weight:800;font-size:20px;letter-spacing:.2px}.brand span{color:#69d8c6}.tag{font-size:13px;color:#c4d0df}
main{max-width:1120px;margin:40px auto;padding:0 24px}.intro h1{font-size:34px;margin:0 0 10px}.intro p{color:var(--muted);font-size:16px;line-height:1.65;margin:0}
.layout{display:grid;grid-template-columns:350px 1fr;gap:24px;margin-top:28px}.panel{background:white;border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:0 8px 28px #1320330b}
.panel h2{font-size:18px;margin:0 0 16px}.drop{min-height:260px;border:2px dashed #cbd6e3;border-radius:14px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:18px;color:var(--muted);cursor:pointer;background:#fbfcfe}
.drop strong{color:var(--ink);font-size:16px;margin:10px}.drop small{line-height:1.5}input[type=file]{display:none}.preview{display:none;width:100%;max-height:340px;object-fit:contain;border-radius:12px;background:#edf1f5;margin-top:14px}
.styles{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:18px}.style{border:1px solid var(--line);background:white;border-radius:12px;padding:14px 10px;cursor:pointer;text-align:left;color:var(--ink);transition:.15s}.style:hover,.style.active{border-color:var(--teal);background:var(--pale);box-shadow:0 0 0 2px #0e9f9218}.style b{display:block;font-size:15px;margin-bottom:5px}.style small{color:var(--muted)}.hint{font-size:12px;line-height:1.55;color:var(--muted);margin:14px 0 0}
.result-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px}.result-top h2{margin:0}.state{font-size:13px;color:var(--muted)}.state.busy{color:var(--teal)}.results{display:grid;grid-template-columns:1fr 1fr;gap:14px}.figure{margin:0}.figure img{display:block;width:100%;height:315px;object-fit:contain;background:#eef2f6;border-radius:12px}.figure figcaption{font-size:13px;color:var(--muted);margin:9px 2px}.figure.output{grid-column:span 2}.figure.output img{height:360px}.empty{height:315px;border-radius:12px;background:#f7f9fb;border:1px solid #eef2f6;display:grid;place-items:center;color:#8b99aa}
.foot{margin:20px 2px 0;color:#7b8898;font-size:12px;line-height:1.6}.download{display:none;color:var(--teal);font-weight:700;font-size:13px;text-decoration:none}
@media(max-width:800px){main{margin-top:24px}.layout{grid-template-columns:1fr}.intro h1{font-size:27px}.figure img{height:240px}.figure.output img{height:280px}}
</style></head><body>
<header><div class="brand">헤어핏 <span>AI</span></div><div class="tag">사진으로 헤어스타일 미리보기</div></header>
<main><section class="intro"><h1>내 사진으로 스타일을 미리 확인해 보세요</h1><p>사진을 올리고 원하는 스타일 버튼을 누르면, AI가 머리카락 영역을 찾아 결과를 합성합니다.<br>현재 빌드·히피 두 가지 스타일을 지원합니다.</p></section>
<section class="layout"><div class="panel"><h2>1. 사진 올리기</h2><label class="drop" for="file"><span style="font-size:30px">＋</span><strong>사진을 선택하거나 여기에 놓으세요</strong><small>JPG, PNG, WEBP · 한 명의 머리가 잘 보이는 정면 사진 권장</small></label><input id="file" type="file" accept="image/png,image/jpeg,image/webp"><img id="inputPreview" class="preview" alt="업로드한 사진">
<h2 style="margin-top:22px">2. 스타일 선택</h2><div class="styles"><button class="style" data-style="build"><b>빌드 스타일</b><small>스타일 미리보기</small></button><button class="style" data-style="hippie"><b>히피 스타일</b><small>스타일 미리보기</small></button></div>
<p class="hint">현재 모델은 머리카락의 색과 질감 변화가 중심이며, 길이·컬 형태를 크게 바꾸는 능력은 제한적입니다. 조명·각도·가림에 따라 마스크가 달라질 수 있습니다.</p></div>
<div class="panel"><div class="result-top"><h2>변환 결과</h2><span id="state" class="state">사진을 올린 뒤 스타일을 선택하세요.</span><a id="download" class="download" download="hairstyle-preview.png">결과 저장 ↓</a></div><div class="results"><figure class="figure"><div id="maskEmpty" class="empty">머리카락 마스크가 여기에 표시됩니다.</div><img id="maskResult" style="display:none" alt="예측한 머리카락 마스크"><figcaption>AI가 찾은 머리카락 영역</figcaption></figure><figure class="figure"><div id="outputEmpty" class="empty">선택한 스타일 결과가 여기에 표시됩니다.</div><img id="outputResult" style="display:none" alt="헤어스타일 변환 결과"><figcaption>스타일 적용 후 원본 사진과 합성</figcaption></figure></div><p class="foot">미용 상담용 연구 프로토타입입니다. 결과는 시술 결과를 보장하지 않으며, 사진은 이 컴퓨터에서 처리됩니다.</p></div></section></main>
<script>
const fileInput=document.getElementById('file'), preview=document.getElementById('inputPreview'), state=document.getElementById('state');let currentFile=null;
fileInput.addEventListener('change',()=>{currentFile=fileInput.files[0]||null;if(!currentFile)return;preview.src=URL.createObjectURL(currentFile);preview.style.display='block';state.textContent='사진을 확인하고 스타일을 선택하세요.';});
document.querySelectorAll('.style').forEach(btn=>btn.addEventListener('click',async()=>{if(!currentFile){state.textContent='먼저 사진을 선택해 주세요.';return;}document.querySelectorAll('.style').forEach(b=>b.classList.remove('active'));btn.classList.add('active');state.textContent='머리카락을 찾고 스타일을 적용하는 중…';state.classList.add('busy');document.querySelectorAll('.style').forEach(b=>b.disabled=true);try{const data=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(currentFile);});const res=await fetch('/api/transform',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:data,style:btn.dataset.style})});const out=await res.json();if(!res.ok)throw new Error(out.error||'변환에 실패했습니다.');document.getElementById('maskResult').src=out.mask;document.getElementById('maskResult').style.display='block';document.getElementById('maskEmpty').style.display='none';document.getElementById('outputResult').src=out.result;document.getElementById('outputResult').style.display='block';document.getElementById('outputEmpty').style.display='none';const dl=document.getElementById('download');dl.href=out.result;dl.style.display='inline';state.textContent='완료 · '+(btn.dataset.style==='build'?'빌드':'히피')+' 스타일';}catch(e){state.textContent=e.message;}finally{state.classList.remove('busy');document.querySelectorAll('.style').forEach(b=>b.disabled=false);}}));
const drop=document.querySelector('.drop');drop.addEventListener('dragover',e=>{e.preventDefault();drop.style.borderColor='var(--teal)';});drop.addEventListener('dragleave',()=>drop.style.borderColor='');drop.addEventListener('drop',e=>{e.preventDefault();drop.style.borderColor='';const f=e.dataTransfer.files[0];if(f){const transfer=new DataTransfer();transfer.items.add(f);fileInput.files=transfer.files;fileInput.dispatchEvent(new Event('change'));}});
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    service = None
    inference_lock = threading.Lock()

    def _send(self, status, payload, content_type="application/json; charset=utf-8"):
        data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, '{"status":"ok"}')
        else:
            self._send(404, '{"error":"Not found"}')

    def do_POST(self):
        if self.path != "/api/transform":
            self._send(404, '{"error":"Not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("사진 크기는 16MB 이하로 올려 주세요.")
            request = json.loads(self.rfile.read(length))
            style = request.get("style")
            data_url = request.get("image", "")
            if "," not in data_url or not data_url.startswith("data:image/"):
                raise ValueError("지원되는 이미지 파일을 선택해 주세요.")
            image_bytes = base64.b64decode(data_url.split(",", 1)[1], validate=True)
            with Image.open(BytesIO(image_bytes)) as opened:
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise ValueError("사진 해상도가 너무 큽니다. 더 작은 사진을 사용해 주세요.")
                image = opened.convert("RGB")
            with self.inference_lock:
                mask, result = self.service.transform(image, style)
            def encode(picture):
                buffer = BytesIO()
                picture.save(buffer, format="PNG")
                return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            self._send(200, json.dumps({"mask": encode(mask), "result": encode(result)}))
        except (ValueError, UnidentifiedImageError, json.JSONDecodeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False))
        except Exception as exc:
            print("요청 처리 오류:", repr(exc), flush=True)
            self._send(500, json.dumps({"error": "변환에 실패했습니다. 서버 로그를 확인해 주세요."}, ensure_ascii=False))

    def log_message(self, fmt, *args):
        print("[web]", fmt % args, flush=True)


def main():
    parser = argparse.ArgumentParser(description="사진으로 헤어스타일 미리보기 웹 앱")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    Handler.service = HairstyleService()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"웹 앱 실행: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
