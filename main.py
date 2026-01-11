"""
RAG pipeline for Enterprise RAG Challenge
"""

import os
import sys
import json
import hashlib
import subprocess
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Union
from tqdm import tqdm
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# ---------------- CONFIG ----------------
PDF_DIR = Path("data/pdfs")
QUESTIONS_FILE = Path("data/questions.json")
INDEX_DIR = Path("index")
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
METADATA_FILE = INDEX_DIR / "metadata.json"
BATCH_SIZE = 64
CHUNK_SIZE = 600  # Уменьшил для точности
CHUNK_OVERLAP = 100
TOP_K = 8  # Увеличил
OLLAMA_MODEL = "llama2"  # Попробуй эту модель: ollama pull llama3.2:3b
TEAM_EMAIL = "m.kozmanov@alumni.nsu.ru"
SUBMISSION_NAME = "kozmanov_optimized"
SUBMISSION_OUT = Path(f"submission_{SUBMISSION_NAME}.json")


# ----------------------------------------

def sha1_of_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pdfs(pdf_dir: Path) -> List[Dict]:
    docs = []
    if not pdf_dir.exists():
        print(f"PDF directory not found: {pdf_dir}")
        return docs

    pdf_files = list(pdf_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")

    for pdf_path in tqdm(pdf_files, desc="Loading PDFs"):
        pdf_sha = sha1_of_file(pdf_path)
        try:
            reader = PdfReader(str(pdf_path))
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({
                        "text": text,
                        "pdf_name": pdf_path.name,
                        "pdf_sha1": pdf_sha,
                        "page_index": i
                    })
        except Exception as e:
            print(f"Skipping {pdf_path.name}: {e}")
            continue

    print(f"Loaded {len(docs)} pages from PDFs")
    return docs


def chunk_documents(docs: List[Dict]) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []
    for doc in tqdm(docs, desc="Chunking documents"):
        splits = splitter.split_text(doc["text"])
        for s in splits:
            if s.strip():
                chunks.append({
                    "text": s,
                    "pdf_name": doc["pdf_name"],
                    "pdf_sha1": doc["pdf_sha1"],
                    "page_index": doc["page_index"]
                })

    print(f"Created {len(chunks)} chunks")
    return chunks


def compute_or_load_embeddings(chunks: List[Dict]) -> tuple:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    if EMBEDDINGS_FILE.exists() and METADATA_FILE.exists():
        print("Loading cached embeddings...")
        embeddings = np.load(EMBEDDINGS_FILE)
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        return embeddings, metadata

    print("Computing embeddings...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]

    embeddings_list = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i:i + BATCH_SIZE]
        batch_emb = model.encode(batch, show_progress_bar=False)
        embeddings_list.append(batch_emb)

    embeddings = np.vstack(embeddings_list)

    np.save(EMBEDDINGS_FILE, embeddings)
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False)

    return embeddings, chunks


def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))
    return index


def retrieve_with_rerank(question: str, index, embed_model, metadata: List[Dict]) -> List[Dict]:
    q_emb = embed_model.encode([question])
    distances, indices = index.search(q_emb.astype('float32'), TOP_K * 2)

    initial_results = []
    for idx in indices[0]:
        if 0 <= idx < len(metadata):
            initial_results.append(metadata[idx])

    # Re-rank по ключевым словам
    question_lower = question.lower()

    scored = []
    for ctx in initial_results:
        text = ctx["text"].lower()
        score = 0

        # Ключевые слова
        keywords = re.findall(r'\b\w{4,}\b', question_lower)
        for kw in keywords:
            if kw in text and len(kw) > 3:
                score += 2

        # Компании из вопроса
        companies = re.findall(r'"([^"]+)"', question)
        for company in companies:
            if company.lower() in text:
                score += 5

        # Года и кварталы
        years = re.findall(r'20\d{2}', question)
        for year in years:
            if year in text:
                score += 3

        scored.append((score, ctx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [ctx for _, ctx in scored[:TOP_K]]


def format_answer(raw_answer: str, kind: str) -> Any:
    raw_answer = raw_answer.strip()

    if raw_answer.upper() in ["N/A", "NOT FOUND", "NO INFORMATION", "NOT AVAILABLE"]:
        return "N/A"

    if kind == "number":
        numbers = re.findall(r'-?\d+[,.]?\d*', raw_answer)
        if numbers:
            try:
                num_str = numbers[0].replace(',', '')
                num = float(num_str)
                return int(num) if num.is_integer() else num
            except:
                return "N/A"
        return "N/A"

    elif kind == "boolean":
        raw_lower = raw_answer.lower()
        if "yes" in raw_lower or "true" in raw_lower:
            return "True"
        elif "no" in raw_lower or "false" in raw_lower:
            return "False"
        return "False"

    elif kind == "name":
        if raw_answer and raw_answer != "N/A":
            # Очистка
            clean = re.sub(r'^(the|name|company|answer|result|is|are|was|were)\s+',
                           '', raw_answer, flags=re.IGNORECASE)
            clean = clean.strip('"\' ')
            return clean
        return "N/A"

    return "N/A"


def extract_comparison_answer(question: str, contexts: List[Dict]) -> str:
    """Специальная обработка для сравнений lowest/highest"""
    companies = re.findall(r'"([^"]+)"', question)
    if not companies:
        return "N/A"

    # Ищем метрики
    metrics = []
    if "revenue" in question.lower():
        metrics = ["revenue", "sales", "income"]
    elif "assets" in question.lower():
        metrics = ["assets", "total assets"]
    elif "income" in question.lower() or "profit" in question.lower():
        metrics = ["net income", "profit", "earnings"]

    company_values = {}

    for ctx in contexts:
        text = ctx["text"]
        for company in companies:
            if company.lower() in text.lower():
                # Ищем числа рядом
                lines = text.split('\n')
                for line in lines:
                    if company.lower() in line.lower():
                        # Ищем метрики
                        for metric in metrics:
                            if metric in line.lower():
                                numbers = re.findall(r'\d+[,.]?\d*\s*[MB]?', line)
                                if numbers:
                                    try:
                                        num_str = numbers[0].replace(',', '').replace('M', 'e6').replace('B', 'e9')
                                        num = float(num_str)
                                        if company not in company_values:
                                            company_values[company] = []
                                        company_values[company].append(num)
                                    except:
                                        pass

    if company_values:
        # Берем среднее для каждой компании
        avg_values = {}
        for company, values in company_values.items():
            avg_values[company] = sum(values) / len(values)

        if "lowest" in question.lower():
            return min(avg_values.items(), key=lambda x: x[1])[0]
        elif "highest" in question.lower():
            return max(avg_values.items(), key=lambda x: x[1])[0]

    return "N/A"


def generate_answer_optimized(question_text: str, kind: str, contexts: List[Dict]) -> str:
    if not contexts:
        return "N/A"

    # Особый случай для сравнений
    if "lowest" in question_text.lower() or "highest" in question_text.lower():
        return extract_comparison_answer(question_text, contexts)

    # Собираем контекст
    context_parts = []
    for i, ctx in enumerate(contexts[:4]):
        context_parts.append(f"[Excerpt {i + 1} from {ctx['pdf_name']}]\n{ctx['text'][:500]}")

    context_text = "\n\n---\n".join(context_parts)

    # Шаблон промпта
    prompt = f"""You are a financial data analyst. Extract information EXACTLY as written.

DOCUMENT EXCERPTS:
{context_text}

QUESTION: {question_text}

ANSWER TYPE: {kind}

STRICT RULES:
1. Answer ONLY based on excerpts above
2. If information is NOT in excerpts, return "N/A"
3. No explanations, assumptions, or external knowledge
4. Extract EXACT values, names, or facts

SPECIAL CASES:
- For boolean: "True" only if explicitly mentioned, otherwise "False"
- For numbers: extract the exact number
- For names/companies: extract exact name
- For comparisons: compare ONLY numbers found in excerpts

YOUR ANSWER (value only):"""

    try:
        proc = subprocess.run(
            ["ollama", "run", OLLAMA_MODEL],
            input=prompt.encode("utf-8"),
            capture_output=True,
            timeout=120
        )

        if proc.returncode == 0:
            output = proc.stdout.decode("utf-8").strip()
            # Чистим вывод
            lines = [l.strip() for l in output.split('\n') if l.strip()]
            for line in lines:
                if line and not line.startswith('>') and not line.startswith('?'):
                    # Убираем префиксы
                    clean_line = re.sub(r'^(answer|result|output|value)[:.]?\s*', '', line, flags=re.IGNORECASE)
                    return clean_line.strip()
            return lines[-1] if lines else "N/A"
        return "N/A"
    except subprocess.TimeoutExpired:
        print(f"⚠️  Timeout: {question_text[:40]}...")
        return "N/A"
    except Exception as e:
        print(f"⚠️  Error: {e}")
        return "N/A"


def post_process_answer(answer: str, question: str, kind: str) -> str:
    """Финальная очистка ответа"""
    if answer == "N/A":
        return "N/A"

    answer = answer.strip()

    # Boolean
    if kind == "boolean":
        if answer.lower() in ["true", "yes", "y"]:
            return "True"
        elif answer.lower() in ["false", "no", "n"]:
            return "False"
        elif "if there is no mention" in question.lower():
            return "False"

    # Числа
    if kind == "number":
        # Убираем валюты и текст
        answer = re.sub(r'[€$£¥]', '', answer)
        answer = re.sub(r'\s*(million|thousand|billion|m|k|b)\s*', '', answer, flags=re.IGNORECASE)

    # Названия компаний
    if kind == "name" and '"' in question:
        # Проверяем что ответ - одна из компаний в кавычках
        companies = re.findall(r'"([^"]+)"', question)
        if companies and answer not in companies:
            # Ищем частичное совпадение
            for company in companies:
                if company.lower() in answer.lower() or answer.lower() in company.lower():
                    return company

    return answer


def main(OLLAMA_MODEL=None):
    print("Enterprise RAG Challenge - OPTIMIZED VERSION")
    print("=" * 50)

    # Проверяем модель
    try:
        test = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if OLLAMA_MODEL not in test.stdout:
            print(f"⚠️  Model {OLLAMA_MODEL} not found!")
            print("Install with: ollama pull llama3.2:3b")
            print("Using gemma3:1b as fallback")
            OLLAMA_MODEL = "gemma3:1b"
    except:
        pass

    if EMBEDDINGS_FILE.exists() and METADATA_FILE.exists():
        print("Loading cached embeddings...")
        embeddings = np.load(EMBEDDINGS_FILE)
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    else:
        print("[1/4] Loading PDFs...")
        docs = load_pdfs(PDF_DIR)
        if not docs:
            print("No PDFs loaded")
            return

        print("[2/4] Creating chunks...")
        chunks = chunk_documents(docs)

        print("[3/4] Computing embeddings...")
        embeddings, metadata = compute_or_load_embeddings(chunks)

    print("[4/4] Building index...")
    index = build_faiss_index(embeddings)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    if not QUESTIONS_FILE.exists():
        print(f"Questions file not found: {QUESTIONS_FILE}")
        return

    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)

    print(f"Loaded {len(questions_data)} questions")

    # Генерируем ответы
    answers = []
    for i, q in enumerate(tqdm(questions_data, desc="Processing questions")):
        question_text = q["text"]
        kind = q["kind"]

        # Получаем контекст
        contexts = retrieve_with_rerank(question_text, index, embed_model, metadata)

        # Генерируем ответ
        raw_answer = generate_answer_optimized(question_text, kind, contexts)

        # Пост-обработка
        processed_answer = post_process_answer(raw_answer, question_text, kind)

        # Форматируем
        final_answer = format_answer(processed_answer, kind)

        # Ссылки только для НЕ-N/A и НЕ-False
        references = []
        if contexts and final_answer != "N/A" and final_answer != "False":
            references.append({
                "pdf_sha1": contexts[0]["pdf_sha1"],
                "page_index": contexts[0]["page_index"]
            })

        answers.append({
            "value": final_answer,
            "references": references,
            "question_text": question_text
        })

        # Пауза чтобы не перегружать
        if (i + 1) % 10 == 0:
            time.sleep(2)

    # Создаем сабмишн
    submission = {
        "team_email": TEAM_EMAIL,
        "submission_name": SUBMISSION_NAME,
        "answers": answers
    }

    SUBMISSION_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(SUBMISSION_OUT, 'w', encoding='utf-8') as f:
        json.dump(submission, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Submission saved: {SUBMISSION_OUT}")

    # Статистика
    print("\n📊 STATISTICS:")
    stats = {"N/A": 0, "Numbers": 0, "True": 0, "False": 0, "Names": 0}
    for ans in answers:
        val = ans["value"]
        if val == "N/A":
            stats["N/A"] += 1
        elif isinstance(val, (int, float)):
            stats["Numbers"] += 1
        elif val == "True":
            stats["True"] += 1
        elif val == "False":
            stats["False"] += 1
        else:
            stats["Names"] += 1

    for k, v in stats.items():
        print(f"  {k}: {v}")

    print(f"\n📤 Submit at: http://5.35.3.130:800/docs")
    print("   Use button 'Выбор файла'")


if __name__ == "__main__":
    main()