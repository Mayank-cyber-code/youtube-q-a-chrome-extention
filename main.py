import os
import tempfile
import shutil
import re
import logging
import time
import random
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, Cookie
from fastapi.middleware.cors import CORSMiddleware
from itsdangerous import URLSafeSerializer

import yt_dlp
import webvtt
import wikipedia
from deep_translator import GoogleTranslator
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.cloud import storage, monitoring_v3
from google.protobuf.timestamp_pb2 import Timestamp

from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ====== Config ======
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
SECRET_KEY = os.getenv("SECRET_KEY", "change-this-secret")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
PROJECT_ID = "youtube-chatbot-468608"
COOKIES_PATH = "cookies.txt"
DISABLE_AUTH = os.getenv("DISABLE_AUTH", "False").lower() == "true"

VECTORSTORE_ROOT = Path("vectorstores")
VECTORSTORE_ROOT.mkdir(exist_ok=True)
serializer = URLSafeSerializer(SECRET_KEY, salt="oauth-session")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

gcs_client = storage.Client()
bucket = gcs_client.bucket(GCS_BUCKET_NAME) if GCS_BUCKET_NAME else None

memory_cache = {}

# ====== FastAPI App ======
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"], allow_credentials=True
)

# ====== Utility ======
def extract_video_id(url: str):
    m = re.search(r"(?:v=|/|embed|youtu.be|shorts)/?([^&?/]{11})", url)
    if not m:
        raise ValueError("Invalid YouTube URL")
    return m.group(1)

def ytapi_list_captions(video_id):
    try:
        service = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        return service.captions().list(part="id,snippet", videoId=video_id).execute().get("items", [])
    except HttpError as e:
        logger.warning(f"YouTube captions API error: {e}")
        return []

def download_subtitles(video_url, tmp_dir, retries=3, backoff=2.0):
    try:
        ytapi_list_captions(extract_video_id(video_url))
    except Exception as e:
        logger.warning(f"Caption list error: {e}")
    opts = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": "vtt",
        "outtmpl": f"{tmp_dir}/%(id)s.%(ext)s",
        "quiet": True,
    }
    if os.path.exists(COOKIES_PATH):
        opts["cookiefile"] = COOKIES_PATH
    delay = 1.0
    for i in range(retries):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video_url)
            for f in Path(tmp_dir).glob("*.vtt"):
                return str(f), info
        except Exception as e:
            logger.warning(f"Subtitle download attempt {i+1} failed: {e}")
            if i < retries - 1:
                time.sleep(delay + random.uniform(0, 0.5))
                delay *= backoff
    logger.error("Subtitle download failed")
    return None, {"title": "", "description": ""}

def parse_subtitle(vtt_path):
    if not vtt_path or not Path(vtt_path).exists():
        return ""
    return " ".join(c.text.strip() for c in webvtt.read(vtt_path) if c.text)

def translate_to_english(text):
    if not text.strip():
        return text
    try:
        return GoogleTranslator(source="auto", target="en").translate(text)
    except Exception:
        return text

def get_memory(session_id):
    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        messages=memory_cache.get(session_id, []),
        output_key="answer"
    )

def save_memory(session_id, mem):
    memory_cache[session_id] = mem.load_memory_variables({}).get("chat_history", [])

def check_cache(video_id):
    if not bucket:
        return None
    tb = bucket.blob(f"{video_id}/transcript.txt")
    vb = bucket.blob(f"{video_id}/vectorstore.zip")
    if tb.exists() and vb.exists():
        dirpath = VECTORSTORE_ROOT / video_id
        dirpath.mkdir(exist_ok=True)
        zip_path = dirpath / "vecstore.zip"
        vb.download_to_filename(zip_path)
        shutil.unpack_archive(zip_path, dirpath)
        transcript = tb.download_as_text()
        return transcript, dirpath
    return None

def save_cache(video_id, transcript, vec_dir):
    if not bucket:
        return
    bucket.blob(f"{video_id}/transcript.txt").upload_from_string(transcript)
    zipf = Path(tempfile.gettempdir()) / f"{video_id}.zip"
    shutil.make_archive(zipf.with_suffix(""), 'zip', vec_dir)
    bucket.blob(f"{video_id}/vectorstore.zip").upload_from_filename(zipf)

def log_similarity_metric(project_id: str, similarity: float):
    try:
        client = monitoring_v3.MetricServiceClient()
        name = f"projects/{project_id}"
        series = monitoring_v3.TimeSeries()
        series.metric.type = "custom.googleapis.com/youtube_chatbot/similarity_score"
        series.resource.type = "global"
        point = monitoring_v3.Point()
        point.value.double_value = float(similarity)
        t = Timestamp()
        now = time.time()
        t.seconds = int(now)
        t.nanos = int((now - int(now)) * 1e9)
        point.interval.end_time.CopyFrom(t)
        series.points.append(point)
        client.create_time_series(name=name, time_series=[series])
        logger.info(f"Logged similarity: {similarity}")
    except Exception as e:
        logger.warning(f"Failed similarity logging: {e}")

# ====== API Endpoint ======
@app.post("/api/ask")
async def ask(request: Request, token: str = Cookie(None)):
    if not DISABLE_AUTH:
        if not token or not OPENAI_API_KEY:
            raise HTTPException(401, "Not authenticated or missing API key")
        try:
            serializer.loads(token, salt="oauth-session")
        except:
            raise HTTPException(401, "Invalid session token")
    else:
        logger.warning("⚠ Authentication disabled via DISABLE_AUTH=True")

    if not OPENAI_API_KEY:
        raise HTTPException(500, "Missing OpenAI API key")

    data = await request.json()
    video_url = data.get("video_url", "")
    question = data.get("question", "")
    session = data.get("session_id", "default")
    vid = extract_video_id(video_url)

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    cached = check_cache(vid)
    if cached:
        transcript, vdir = cached
        store = FAISS.load_local(str(vdir), embeddings, allow_dangerous_deserialization=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            file, info = download_subtitles(video_url, tmp)
            text = parse_subtitle(file) if file else ""
            if text.strip():
                transcript = translate_to_english(text)
            else:
                try:
                    transcript = wikipedia.summary(info.get("title") or info.get("description") or "", sentences=3)
                except:
                    transcript = "No transcript available."
            chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(
                [Document(page_content=transcript)]
            )
            store = FAISS.from_documents(chunks, embeddings)
            outdir = VECTORSTORE_ROOT / vid
            if outdir.exists():
                shutil.rmtree(outdir)
            store.save_local(str(outdir))
            save_cache(vid, transcript, outdir)

    mem = get_memory(session)
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=store.as_retriever(search_kwargs={"k": 3}),
        memory=mem,
        return_source_documents=True,
        output_key="answer"
    )

    start = time.perf_counter()
    result = chain.invoke({"question": question})
    answer = result.get("answer", "").strip()
    sources = result.get("source_documents", [])

    sim = cosine_similarity(
        np.array(embeddings.embed_query(transcript)).reshape(1, -1),
        np.array(embeddings.embed_query(question)).reshape(1, -1)
    )[0][0]

    fallback_conditions = (not sources) or (any(phrase in answer.lower() for phrase in [
        "don't know", "not sure", "sorry", "cannot answer", "unable"
    ]))
    if fallback_conditions or sim < 0.65:
        try:
            wiki_ans = wikipedia.summary(question, sentences=3)
            if wiki_ans:
                answer = wiki_ans
        except:
            pass

    log_similarity_metric(PROJECT_ID, sim)
    save_memory(session, mem)

    return {
        "answer": answer,
        "similarity": round(sim, 3),
        "latency": round(time.perf_counter() - start, 2)
    }

# ====== Main Runner ======
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080)
