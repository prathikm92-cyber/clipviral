import json, os, re, shutil, subprocess, uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for p in (UPLOADS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ClipViral API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(503, "Set OPENAI_API_KEY in backend/.env to enable AI analysis.")
    return OpenAI(api_key=key)

def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name or "video.mp4")

def parse_youtube(url: str):
    patterns = [
        r"(?:youtube\.com/watch\?v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None

@app.get("/health")
def health():
    return {"ok": True, "service": "clipviral-api"}

@app.post("/api/projects/url")
def create_url_project(payload: dict):
    url = str(payload.get("url", "")).strip()
    video_id = parse_youtube(url)
    if not video_id:
        raise HTTPException(400, "Enter a valid YouTube video URL.")
    return {
        "project_id": str(uuid.uuid4()),
        "video_id": video_id,
        "source_url": url,
        "status": "awaiting_authorized_upload",
        "message": "URL recognized. Upload an authorized source video file to analyze and render clips."
    }

@app.post("/api/projects/upload")
async def upload_video(file: UploadFile = File(...), source_url: Optional[str] = Form(None)):
    ext = Path(file.filename or "").suffix.lower()
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
    if ext not in allowed:
        raise HTTPException(400, "Upload an MP4, MOV, MKV, WEBM or M4V video.")
    max_mb = int(os.getenv("MAX_UPLOAD_MB", "800"))
    project_id = str(uuid.uuid4())
    dest = UPLOADS / f"{project_id}{ext}"
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_mb * 1024 * 1024:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"File exceeds the {max_mb} MB upload limit.")
                out.write(chunk)
    finally:
        await file.close()
    return {"project_id": project_id, "filename": safe_name(file.filename), "size_bytes": size,
            "source_url": source_url, "status": "uploaded"}

def transcribe(path: Path):
    c = client()
    model = os.getenv("OPENAI_TRANSCRIPTION_MODEL", "whisper-1")
    # OpenAI transcription endpoints have upload-size limits; split large files into
    # audio chunks with FFmpeg before sending.
    audio_dir = path.parent / f"{path.stem}_audio"
    audio_dir.mkdir(exist_ok=True)
    pattern = str(audio_dir / "part_%03d.mp3")
    cmd = ["ffmpeg", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
           "-b:a", "64k", "-f", "segment", "-segment_time", "600", "-reset_timestamps", "1", pattern]
    subprocess.run(cmd, check=True, capture_output=True)
    chunks = sorted(audio_dir.glob("part_*.mp3"))
    if not chunks:
        raise RuntimeError("Could not extract audio. Check that FFmpeg is installed and the video has an audio track.")
    segments, offset = [], 0.0
    for chunk in chunks:
        with chunk.open("rb") as f:
            result = c.audio.transcriptions.create(
                model=model, file=f, response_format="verbose_json", timestamp_granularities=["segment"]
            )
        raw = result.model_dump() if hasattr(result, "model_dump") else result
        for seg in raw.get("segments", []):
            segments.append({
                "start": float(seg.get("start", 0)) + offset,
                "end": float(seg.get("end", 0)) + offset,
                "text": seg.get("text", "").strip()
            })
        # chunks are exactly 10 minutes except the last
        offset += 600.0
    shutil.rmtree(audio_dir, ignore_errors=True)
    return segments

def analyze_moments(segments):
    if not segments:
        raise RuntimeError("No speech was detected in this video.")
    transcript = "\n".join(
        f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments
    )
    # Keep prompt manageable while preserving timestamped transcript.
    if len(transcript) > 100000:
        transcript = transcript[:100000]
    prompt = f"""You are an expert short-form video editor. Analyze this timestamped transcript and identify up to 8 self-contained moments suitable for YouTube Shorts.
Return ONLY valid JSON with keys: overall_potential (0-100), summary, audience, improvements (array of strings), clips (array).
Each clip must have: start (seconds), end (seconds), score (0-100), moment_type, reason, hook, title, description, hashtags (array), caption (short social caption), cta.
Rules: clips must be 15-60 seconds, have a clear context and payoff, avoid misleading out-of-context edits, and use only timestamps supported by transcript. Prefer distinct moments. Scores are heuristic editorial potential, not view predictions. If transcript is sparse, return fewer clips.
TRANSCRIPT:
{transcript}"""
    response = client().chat.completions.create(
        model=os.getenv("OPENAI_ANALYSIS_MODEL", "gpt-4.1-mini"),
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return careful, valid JSON. Never claim guaranteed virality."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.4
    )
    data = json.loads(response.choices[0].message.content)
    duration = max((s["end"] for s in segments), default=0)
    clean = []
    for item in data.get("clips", []):
        start = max(0, float(item.get("start", 0)))
        end = min(duration, float(item.get("end", 0)))
        if end > start + 5:
            item["start"], item["end"] = start, end
            clean.append(item)
    data["clips"] = sorted(clean, key=lambda x: x.get("score", 0), reverse=True)[:8]
    return data

@app.post("/api/projects/{project_id}/analyze")
def analyze_project(project_id: str):
    matches = list(UPLOADS.glob(project_id + ".*"))
    if not matches:
        raise HTTPException(404, "Uploaded source video not found. Upload the video again.")
    path = matches[0]
    try:
        segments = transcribe(path)
        analysis = analyze_moments(segments)
        (DATA / f"{project_id}.json").write_text(json.dumps({
            "project_id": project_id, "source": path.name,
            "transcript": segments, "analysis": analysis
        }, ensure_ascii=False, indent=2))
        return {"project_id": project_id, "transcript_segments": len(segments), **analysis}
    except HTTPException:
        raise
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode(errors="ignore")[-1200:] if e.stderr else "FFmpeg failed."
        raise HTTPException(500, detail)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {str(e)}")

@app.post("/api/projects/{project_id}/clips/{clip_index}/render")
def render_clip(project_id: str, clip_index: int):
    meta_path = DATA / f"{project_id}.json"
    if not meta_path.exists():
        raise HTTPException(404, "Analyze the project first.")
    meta = json.loads(meta_path.read_text())
    clips = meta["analysis"].get("clips", [])
    if clip_index < 0 or clip_index >= len(clips):
        raise HTTPException(404, "Clip not found.")
    source = UPLOADS / meta["source"]
    clip = clips[clip_index]
    start, end = float(clip["start"]), float(clip["end"])
    out = OUTPUTS / f"{project_id}_{clip_index}.mp4"
    # Build SRT from transcript segments overlapping the selected clip.
    srt_path = OUTPUTS / f"{project_id}_{clip_index}.srt"
    def stamp(sec):
        ms = int(max(0, sec) * 1000)
        h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    lines, n = [], 1
    for seg in meta["transcript"]:
        a, b = max(start, seg["start"]), min(end, seg["end"])
        if b > a and seg["text"].strip():
            lines.extend([str(n), f"{stamp(a-start)} --> {stamp(b-start)}", seg["text"].strip(), ""])
            n += 1
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    # FFmpeg subtitles filter path escaping for Windows/Linux.
    sub = str(srt_path.resolve()).replace("\\", "/").replace(":", r"\:")
    vf = f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920, subtitles='{sub}':force_style='FontName=Arial,FontSize=16,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=150'"
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end-start),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode(errors="ignore")[-1500:] if e.stderr else "FFmpeg render failed."
        raise HTTPException(500, detail)
    return {"download_url": f"/api/download/{out.name}", "filename": out.name}

@app.get("/api/download/{filename}")
def download(filename: str):
    if not re.fullmatch(r"[a-f0-9-]+_\d+\.mp4", filename):
        raise HTTPException(400, "Invalid filename.")
    path = OUTPUTS / filename
    if not path.exists():
        raise HTTPException(404, "Rendered clip not found.")
    return FileResponse(path, media_type="video/mp4", filename=filename)
