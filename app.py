"""Local web UI for photo-based hairstyle and hair-color previews."""
import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from hairstyle_service import HairstyleService


MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000

PAGE = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>헤어핏 AI | 헤어 컬러 미리보기</title>
<style>
:root{--ink:#182235;--muted:#647188;--accent:#7357d9;--pale:#f1edff;--line:#e1e5ee;--bg:#f6f7fb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Arial,"Malgun Gothic",sans-serif}
header{padding:18px max(22px,calc((100vw - 1120px)/2));background:#151626;color:#fff;display:flex;align-items:center;justify-content:space-between}.brand{font-size:20px;font-weight:800}.brand span{color:#bbaaff}.tag{font-size:13px;color:#d2d0e4}
main{max-width:1120px;margin:34px auto;padding:0 22px}.intro h1{font-size:32px;margin:0 0 8px}.intro p{color:var(--muted);line-height:1.65;margin:0}.layout{display:grid;grid-template-columns:360px 1fr;gap:20px;margin-top:24px}.panel{background:#fff;border:1px solid var(--line);border-radius:18px;padding:20px;box-shadow:0 8px 26px #2029430a}.panel h2{font-size:17px;margin:0 0 12px}.drop{min-height:150px;border:2px dashed #cbd1df;border-radius:14px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:16px;color:var(--muted);cursor:pointer;background:#fcfcfe}.drop strong{color:var(--ink);margin:8px}.drop small{line-height:1.5}input[type=file]{display:none}.preview{display:none;width:100%;max-height:250px;object-fit:contain;border-radius:12px;background:#eef0f5;margin-top:12px}
.section{margin-top:20px}.choices{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.choice{border:1px solid var(--line);background:white;border-radius:11px;padding:10px 6px;cursor:pointer;color:var(--ink);font-size:12px;transition:.15s}.choice:hover,.choice.active{border-color:var(--accent);background:var(--pale);box-shadow:0 0 0 2px #7357d91c}.swatch{width:26px;height:26px;border-radius:50%;display:block;margin:0 auto 6px;border:1px solid #0002}.style-choices{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.style{border:1px solid var(--line);border-radius:11px;background:white;padding:10px 7px;cursor:pointer;text-align:left;color:var(--ink)}.style.active{border-color:var(--accent);background:var(--pale)}.style b{display:block;margin-bottom:4px;font-size:12px}.style small{color:var(--muted);font-size:10px}.hint{font-size:12px;line-height:1.6;color:var(--muted);margin:12px 0 0}
.result-top{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:14px}.result-top h2{margin:0}.state{font-size:13px;color:var(--muted)}.state.busy{color:var(--accent)}.results{display:grid;grid-template-columns:1fr 1fr;gap:12px}.figure{margin:0}.figure img{display:block;width:100%;height:330px;object-fit:contain;background:#eef0f5;border-radius:12px}.figure figcaption{font-size:12px;color:var(--muted);margin:8px 2px}.empty{height:330px;border-radius:12px;background:#fafafd;border:1px solid #eef0f5;display:grid;place-items:center;color:#8992a3;text-align:center;padding:20px}.download{display:none;color:var(--accent);font-weight:700;font-size:13px;text-decoration:none;white-space:nowrap}.foot{margin:16px 2px 0;color:#788195;font-size:12px;line-height:1.6}
@media(max-width:800px){main{margin-top:24px}.layout{grid-template-columns:1fr}.intro h1{font-size:26px}.figure img,.empty{height:260px}}
</style></head><body>
<header><div class="brand">헤어핏 <span>AI</span></div><div class="tag">내 사진으로 헤어 컬러 미리보기</div></header>
<main><section class="intro"><h1>사진에서 머리색을 직접 바꿔보세요</h1><p>사진을 올리면 머리카락 영역을 찾고, 색상 버튼을 누르는 즉시 결과를 보여줍니다.<br>머리카락의 명암과 결을 살려 자연스럽게 색을 입힙니다.</p></section>
<section class="layout"><div class="panel"><h2>1. 사진 올리기</h2><label class="drop" for="file"><span style="font-size:28px">＋</span><strong>사진을 선택하거나 여기로 끌어오세요</strong><small>JPG, PNG, WEBP · 얼굴과 머리카락이 잘 보이는 사진을 권장합니다</small></label><input id="file" type="file" accept="image/png,image/jpeg,image/webp"><img id="inputPreview" class="preview" alt="업로드한 사진">
<div class="section"><h2>2. 바꿀 머리색 선택</h2><div class="choices" id="colors">
<button class="choice active" data-color="dark_brown"><span class="swatch" style="background:#503323"></span>다크 브라운</button>
<button class="choice" data-color="ash_brown"><span class="swatch" style="background:#887e72"></span>애쉬 브라운</button>
<button class="choice" data-color="blonde"><span class="swatch" style="background:#d3b36f"></span>블론드</button>
<button class="choice" data-color="copper"><span class="swatch" style="background:#b9552f"></span>코퍼</button>
<button class="choice" data-color="burgundy"><span class="swatch" style="background:#742d45"></span>버건디</button>
<button class="choice" data-color="black"><span class="swatch" style="background:#201e22"></span>내추럴 블랙</button>
</div></div>
<div class="section"><h2>3. 스타일 프리셋</h2><div class="style-choices"><button class="style active" data-style="color"><b>색상만</b><small>원본 결 유지</small></button><button class="style" data-style="build"><b>빌드</b><small>실험용 모델</small></button><button class="style" data-style="hippie"><b>히피</b><small>실험용 모델</small></button></div></div>
<p class="hint">색상은 선택 즉시 적용됩니다. 스타일 프리셋은 실루엣을 크게 바꾸지 못하는 실험용 모델입니다. 머리카락 분할 결과는 왼쪽 미리보기에서 확인할 수 있습니다.</p></div>
<div class="panel"><div class="result-top"><h2>미리보기 결과</h2><span id="state" class="state">사진을 올리면 다크 브라운 미리보기가 생성됩니다.</span><a id="download" class="download" download="hair-color-preview.png">결과 저장</a></div><div class="results"><figure class="figure"><div id="maskEmpty" class="empty">AI가 찾은 머리카락 영역</div><img id="maskResult" style="display:none" alt="AI가 찾은 머리카락 영역"><figcaption>머리카락 검출 마스크</figcaption></figure><figure class="figure"><div id="outputEmpty" class="empty">변환 결과가 여기에 표시됩니다.</div><img id="outputResult" style="display:none" alt="머리색 변환 결과"><figcaption>선택한 색상 적용 결과</figcaption></figure></div><p class="foot">사진과 변환은 이 컴퓨터에서 처리됩니다. 미용 상담 참고용 프로토타입이며 실제 시술 결과를 보장하지 않습니다.</p></div></section></main>
<script>
const fileInput=document.getElementById('file'),preview=document.getElementById('inputPreview'),state=document.getElementById('state');let currentFile=null,selectedStyle='color',selectedColor='dark_brown',busy=false;
async function render(){if(!currentFile||busy)return;busy=true;state.textContent='머리카락을 찾고 색을 적용하는 중…';state.classList.add('busy');document.querySelectorAll('.choice,.style').forEach(b=>b.disabled=true);try{const image=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(currentFile)});const response=await fetch('/api/transform',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image,style:selectedStyle,hair_color:selectedColor})});const out=await response.json();if(!response.ok)throw new Error(out.error||'변환에 실패했습니다.');const mask=document.getElementById('maskResult'),result=document.getElementById('outputResult');mask.src=out.mask;mask.style.display='block';document.getElementById('maskEmpty').style.display='none';result.src=out.result;result.style.display='block';document.getElementById('outputEmpty').style.display='none';const dl=document.getElementById('download');dl.href=out.result;dl.download='hair-'+selectedColor+'.png';dl.style.display='inline';state.textContent='완료 · '+document.querySelector('[data-color="'+selectedColor+'"]').textContent.trim()+' 적용'}catch(error){state.textContent=error.message}finally{busy=false;state.classList.remove('busy');document.querySelectorAll('.choice,.style').forEach(b=>b.disabled=false)}}
fileInput.addEventListener('change',()=>{currentFile=fileInput.files[0]||null;if(!currentFile)return;preview.src=URL.createObjectURL(currentFile);preview.style.display='block';render()});
document.querySelectorAll('.choice').forEach(button=>button.addEventListener('click',()=>{selectedColor=button.dataset.color;document.querySelectorAll('.choice').forEach(b=>b.classList.toggle('active',b===button));render()}));
document.querySelectorAll('.style').forEach(button=>button.addEventListener('click',()=>{selectedStyle=button.dataset.style;document.querySelectorAll('.style').forEach(b=>b.classList.toggle('active',b===button));render()}));
const drop=document.querySelector('.drop');drop.addEventListener('dragover',event=>{event.preventDefault();drop.style.borderColor='var(--accent)'});drop.addEventListener('dragleave',()=>drop.style.borderColor='');drop.addEventListener('drop',event=>{event.preventDefault();drop.style.borderColor='';const file=event.dataTransfer.files[0];if(file){const transfer=new DataTransfer();transfer.items.add(file);fileInput.files=transfer.files;fileInput.dispatchEvent(new Event('change'))}});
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
            data_url = request.get("image", "")
            if "," not in data_url or not data_url.startswith("data:image/"):
                raise ValueError("지원되는 이미지 파일을 선택해 주세요.")
            image_bytes = base64.b64decode(data_url.split(",", 1)[1], validate=True)
            with Image.open(BytesIO(image_bytes)) as opened:
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise ValueError("사진 해상도가 너무 큽니다. 더 작은 사진을 사용해 주세요.")
                image = opened.convert("RGB")
            style = request.get("style", "color")
            hair_color = request.get("hair_color", "dark_brown")
            with self.inference_lock:
                mask, result = self.service.transform(image, style, hair_color)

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
    parser = argparse.ArgumentParser(description="사진으로 헤어 컬러 미리보기 웹 앱")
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
