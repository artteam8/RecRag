from typing import List, Optional, Union
from pathlib import Path

import os
import tempfile
import asyncio

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    Depends,
    HTTPException,
    status,
    WebSocket,
    WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel

import json
import httpx
from pypdf import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation

from datetime import datetime, timedelta

from jose import JWTError, jwt
from passlib.context import CryptContext

from sqlalchemy import Column, Integer, Text, String, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session

import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("DEBUG: сюда дошли")


# ============================
# Настройки
# ============================

API_ADDRESS = os.environ.get("API_ADDRESS", "127.0.0.1:8888")
MILVUS_API_ADDRESS = os.environ.get("MILVUS_API_ADDRESS", "127.0.0.1:19530")
API_URL = f"http://{API_ADDRESS}/chat/completions"      
PROMPT_ANALYZE_PATH = Path("prompt_analyze.txt")
PROMPT_CHAT_PATH = Path("prompt_chat.txt")
PROMPT_PATIENT_PATH = Path("prompt_patient.txt")

MEDIA_ROOT = Path(__file__).resolve().parent / "media"
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)

SECRET_KEY = "Qx[5B+[X99DpW2KbM?4?SeF$!c#C@o!v"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

SQLALCHEMY_DATABASE_URL = "sqlite:///./medai.db"
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ============================
# БД (SQLAlchemy)
# ============================

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
    if SQLALCHEMY_DATABASE_URL.startswith("sqlite")
    else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

#with engine.begin() as conn:
#    conn.execute(text("DELETE from patients"))

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    diagnosis_short = Column(String, nullable=False)
    result = Column(String, nullable=False)
    patient_result = Column(String)
    files = Column(Text)
    raw_files_text: Optional[str] = Column(Text, nullable=True)
    raw_description: Optional[str] = Column(Text, nullable=True)


# таблица пользователей (минимальная)
class UserTable(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=True)
    hashed_password = Column(String, nullable=False)
    disabled = Column(Integer, default=0)  # 0 / 1


Base.metadata.create_all(bind=engine)

def seed_admin_user():
    """
    Создаёт пользователя admin / 1324, если его ещё нет.
    """
    db = SessionLocal()
    try:
        exists = db.query(UserTable).filter(UserTable.username == "admin").first()
        if exists:
            return

        hashed = pwd_context.hash("1324")

        admin_row = UserTable(
            username="admin@admin",
            full_name="Администратор",
            hashed_password=hashed,
            disabled=0,
        )
        db.add(admin_row)
        db.commit()
    finally:
        db.close()


def seed_patients():
    db = SessionLocal()
    try:
        if db.query(Patient).count() == 0:
            # db.add_all(
            #     [
            #         Patient(
            #             full_name="Иван Петров",
            #             diagnosis_short="Подозрение на грыжу L4-L5",
            #             study_type="МРТ поясничного отдела",
            #         ),
            #         Patient(
            #             full_name="Мария Иванова",
            #             diagnosis_short="Оценка динамики пневмонии",
            #             study_type="КТ органов грудной клетки",
            #         ),
            #         Patient(
            #             full_name="Сергей Смирнов",
            #             diagnosis_short="Объёмное образование печени",
            #             study_type="МРТ брюшной полости",
            #         ),
            #     ]
            # )
            db.commit()
    finally:
        db.close()

try:
    seed_admin_user()
except:
    ...
# seed_patients()

# ============================
# Модели Pydantic
# ============================


class AnalysisResponse(BaseModel):
    result: str
    patient_id: Optional[int] = None


class User(BaseModel):
    username: str
    full_name: Optional[str] = None
    disabled: Optional[bool] = None


class UserInDB(User):
    hashed_password: str


class UserCreate(BaseModel):
    username: str
    password: str
    full_name: Optional[str] = None


class Token(BaseModel):
    access_token: str
    token_type: str


class PatientOut(BaseModel):
    id: int
    full_name: str
    diagnosis_short: str

    class Config:
        orm_mode = True


class CaseOut(BaseModel):
    id: int
    full_name: str
    diagnosis_short: str
    result: Optional[str] = None
    files: Optional[str] = None

    class Config:
        orm_mode = True

class PlanOut(BaseModel):
    id: int
    plan: str
    message: str

    class Config:
        orm_mode = True

class PlanUpdateRequest(BaseModel):
    id: int
    plan: str
    update: bool


# ============================
# Аутентификация / JWT
# ============================

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/token")


def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def get_user(db: Session, username: str) -> Optional[UserInDB]:
    row = db.query(UserTable).filter(UserTable.username == username).first()
    if not row:
        return None
    return UserInDB(
        username=row.username,
        full_name=row.full_name,
        disabled=bool(row.disabled),
        hashed_password=row.hashed_password,
    )


def authenticate_user(db: Session, username: str, password: str) -> Optional[UserInDB]:
    user = get_user(db, username)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)
) -> UserInDB:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Не удалось проверить учетные данные",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = get_user(db, username=username)
    if user is None:
        raise credentials_exception
    if user.disabled:
        raise HTTPException(status_code=400, detail="Пользователь отключен")
    return user


def create_user_db(db: Session, user_in: UserCreate) -> UserInDB:
    exists = db.query(UserTable).filter(UserTable.username == user_in.username).first()
    if exists:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Пользователь с таким логином уже существует",
        )
    row = UserTable(
        username=user_in.username,
        full_name=user_in.full_name,
        hashed_password=hash_password(user_in.password),
        disabled=0,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return UserInDB(
        username=row.username,
        full_name=row.full_name,
        disabled=bool(row.disabled),
        hashed_password=row.hashed_password,
    )


# ============================
# Утилиты для файлов
# ============================


def extract_pdf_text(path: Union[str, Path]) -> str:
    """
    Вытащить текст из PDF (как и раньше, через pypdf).
    """
    reader = PdfReader(str(path))
    chunks: list[str] = []
    for page in reader.pages:
        chunks.append(page.extract_text() or "")
    return "\n".join(chunks)


def extract_docx_text(path: Union[str, Path]) -> str:
    """
    Текст из .docx (Word).
    """
    doc = DocxDocument(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text]
    return "\n".join(paragraphs)


def extract_pptx_text(path: Union[str, Path]) -> str:
    """
    Текст из .pptx (PowerPoint).
    """
    prs = Presentation(str(path))
    chunks: list[str] = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                chunks.append(shape.text)
    return "\n".join(chunks)


def extract_text_fallback(path: Union[str, Path]) -> str:
    """
    Универсальная функция: выбирает парсер по расширению.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return extract_pdf_text(path)
    if ext == ".docx":
        return extract_docx_text(path)
    if ext == ".pptx":
        return extract_pptx_text(path)

    if ext in {".txt", ".md", ".csv", ".log"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


async def extract_from_upload(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or "")[1] or ""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)

    try:
        content = await upload.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        text = extract_text_fallback(tmp_path)
        return text
    finally:
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass

async def retrieve(text: str, db_type="minzdrav") -> str:
    print(db_type)
    payload = {"text": text, "db_type": db_type}
    headers = {"content-type": "application/json"}

    async with httpx.AsyncClient(timeout=1024) as client:
        response = await client.post(MILVUS_API_ADDRESS, json=payload, headers=headers)

    return response.json()["context"], response.json()["doc_name"]

async def call_model(description: str, files_text: str, history="[]", context=True, prompt=True) -> str:
    if history == "":
        history = "[]"
    if prompt:
        system_prompt = PROMPT_ANALYZE_PATH.read_text(encoding="utf-8")
    else:
        system_prompt = PROMPT_CHAT_PATH.read_text(encoding="utf-8")


    chat = [{"role": "system", "content": system_prompt}] + json.loads(history)
    if context:
        user_content = f"Дополнительная информация:\n{description}\n\nТекст из файлов:\n{files_text}"
    
        db_context, minzdrav_doc = await retrieve(files_text)
        russco_db_context, russco_doc = await retrieve(files_text, db_type="russco")
        minzdrav_link = f'\n<a href="https://cr.minzdrav.gov.ru/preview-cr/{minzdrav_doc}">Источник (Минздрав)</a>\n'
        russco_link = f'\n<a href="https://rosoncoweb.ru/standarts/RUSSCO/2025/2025-1-{russco_doc[0]}-{russco_doc[1:]}.pdf">Источник (Russco)</a>\n'
        db_context = "\nМедицинские рекомендации (Минздрав): \n" + db_context
        russco_db_context = "\nМедицинские рекомендации (Russco): \n" + russco_db_context
    
    
        user_content_context = db_context + russco_db_context + user_content
        user_content_container = f"""
        <div style="padding: 15px; margin: 10px 0; border: 1px solid #ddd; border-radius: 5px; background-color: #f9f9f9;">
            {user_content}
        </div>
        """

        chat = chat + [{"role": "user", "content": user_content_context}]
    else:
        chat = chat + [{"role": "user", "content": description}]
        user_content_container = f"""
        <div style="padding: 15px; margin: 10px 0; border: 1px solid #ddd; border-radius: 5px; background-color: #f9f9f9;">
            {description}
        </div>
        """


    payload = {
        "messages": chat,
        "temperature": 0.1,
        "max_tokens": 30000,
    }

    async with httpx.AsyncClient(timeout=1024) as client:
        resp = await client.post(API_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()
    
    print("debug!!!!!!!!!!!")
    answer = data["choices"][0]["message"]["content"]
    if context:
        answer = answer + minzdrav_link + russco_link

    return json.loads(history) + [{"role": "user", "content": user_content_container}] + [{"role": "assistant", "content": answer}]
    #blank_assistant_response = f"""
    #<div style="padding: 15px; margin: 10px 0; border: 1px solid #ddd; border-radius: 5px; background-color: #f9f9f9;">
    #    hi how can i help you?
    #</div>
    #"""
    #return json.loads(history) + [{"role": "user", "content": user_content}] + [{"role": "assistant", "content": blank_assistant_response}]

async def call_model_help(files_text="", user_content="", history="[]") -> str:
    system_prompt = PROMPT_PATIENT_PATH.read_text(encoding="utf-8")
    #history = json.loads(history)

        
    #user_content_container = f"""
    #    <div style="padding: 15px; margin: 10px 0; border: 1px solid #ddd; border-radius: 5px; background-color: #f9f9f9;">
    #        {user_content}
    #    </div>
    #"""


    if files_text != "":
        chat = [{"role": "system", "content": system_prompt}] + [{"role": "assistant", "content": files_text}] #+ history
    else:
        chat = [{"role": "system", "content": system_prompt}] #+ history

    #if user_content != "" and user_content is not None:
    #    chat = chat + [{"role": "user", "content": user_content}]


    payload = {
        "messages": chat,
        "temperature": 0.1,
        "max_tokens": 30000,
    }

    async with httpx.AsyncClient(timeout=1024) as client:
        resp = await client.post(API_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()

    """
    ret = history
    if files_text != "":
        ret = [{"role": "assistant", "content": files_text}] + ret
    if user_content != "":
        ret = ret + [{"role": "user", "content": user_content}]
    ret = ret + [data["choices"][0]["message"]["content"]]
    """

    #return ret
    return data["choices"][0]["message"]["content"]



# ============================
# Приложение FastAPI
# ============================

app = FastAPI(title="MedAI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # в проде укажи конкретный домен фронтенда
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- AUTH ----------


@app.post("/register", response_model=User)
async def register_user(user_in: UserCreate, db: Session = Depends(get_db)):
    user = create_user_db(db, user_in)
    return user


@app.post("/api/token", response_model=Token)
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = authenticate_user(db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неправильный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}


# ---------- PATIENTS ----------


@app.get("/api/patients", response_model=List[PatientOut])
async def list_patients(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    #return db.query(Patient).all()
    return db.query(Patient).order_by(Patient.id.desc()).all()


# ---------- ANALYZE (как у тебя) ----------

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_http(
    full_name: str = Form(...),
    diagnosis_short: str = Form(...),
    files: Optional[List[UploadFile]] = File(None),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    texts: list[str] = []
    saved_files: list[dict] = []

    if files:
        for file in files:
            text = await extract_from_upload(file)
            texts.append(f"Файл: {file.filename}\n---\n{text}")

            safe_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}_{file.filename or 'file'}"
            dest_path = MEDIA_ROOT / safe_name
            file.file.seek(0)
            content = await file.read()
            dest_path.write_bytes(content)

            saved_files.append({
                "name": file.filename,
                "path": f"/media/{safe_name}",
            })

            await file.close()

    joined_files = "\n\n".join(texts) if texts else "(файлы не прочитаны)"

    # пока только создаём заготовку пациента (без результата)
    patient = Patient(
        full_name=full_name,
        diagnosis_short=diagnosis_short,
        result="",  # заполнит WebSocket
        files=json.dumps(saved_files, ensure_ascii=False),
        raw_files_text=joined_files,      # если нужно, поле в модели
        raw_description=description or "",# тоже отдельное поле
    )
    db.add(patient)
    db.commit()
    db.refresh(patient)

    return AnalysisResponse(
        result="",          # или "Задача поставлена"
        patient_id=patient.id,
    )

@app.websocket("/api/analyze/ws")
async def analyze_ws(websocket: WebSocket, db: Session = Depends(get_db)):
    await websocket.accept()
    try:
        # ждём JSON { patient_id: ... }
        data = await websocket.receive_json()
        patient_id = data.get("patient_id")
        if not patient_id:
            await websocket.send_json({"type": "error", "message": "patient_id is required"})
            await websocket.close()
            return

        patient: Patient = db.query(Patient).get(patient_id)
        if not patient:
            await websocket.send_json({"type": "error", "message": "Пациент не найден"})
            await websocket.close()
            return

        await websocket.send_json({"type": "status", "message": "Запускаем анализ..."})

        history = patient.result

        # вызываем модель
        history = await call_model(
            description=getattr(patient, "raw_description", "") or "не указан",
            files_text=getattr(patient, "raw_files_text", "(файлы не прочитаны)"),
            history=history
        )

        # сохраняем результат
        patient.result = json.dumps(history)
        db.commit()
        db.refresh(patient)

        await websocket.send_json({
            "type": "result",
            "result": history,
            "patient_id": patient.id,
        })
        await websocket.close()

    except WebSocketDisconnect:
        return
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        await websocket.close()


@app.get("/api/case-data", response_model=CaseOut)
async def get_case_data(
    id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    patient = db.query(Patient).filter(Patient.id == id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Пациент не найден")
    return patient



@app.post("/api/plan", response_model=PlanOut)
async def update_plan(
    request_data: PlanUpdateRequest,          # JSON body automatically parsed
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Use request_data.id, request_data.plan, request_data.update
    patient = db.query(Patient).filter(Patient.id == request_data.id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Пациент не найден")

    if request_data.update:
        patient.raw_description = request_data.plan
        db.commit()
        db.refresh(patient)
        # Return an object matching PlanOut
        return {
            "id": patient.id,
            "plan": patient.raw_description,
            "message": "План обновлен"
        }
    else:
        # Even if not updating, you might still want to return current plan
        return {
            "id": patient.id,
            "plan": patient.raw_description,
            "message": "Текущий план (не сохранен)"
        }





#@app.get("/api/case-public-data/ws", response_model=CaseOut)
@app.websocket("/api/case-public-data/ws")
async def get_public_case_data(websocket: WebSocket, db: Session = Depends(get_db)):
    await websocket.accept()
    try:
        # ждём JSON { patient_id: ... }
        data = await websocket.receive_json()
        patient_id = data.get("patient_id")
        if not patient_id:
            await websocket.send_json({"type": "error", "message": "patient_id is required"})
            await websocket.close()
            return

        patient: Patient = db.query(Patient).get(patient_id)
        if not patient:
            await websocket.send_json({"type": "error", "message": "Пациент не найден"})
            await websocket.close()
            return
        

        logging.info(patient.raw_description)
        logging.info(patient.patient_result)

        await websocket.send_json({"type": "status", "message": "Запускаем анализ..."})
        #if not patient.patient_result or patient.patient_result is None:
        ai_patient_result = await call_model_help(files_text=patient.raw_description)
        #else:
        #    ai_patient_result = await call_model_help(files_text=patient.raw_description, history=patient.patient_result)

        patient.patient_result = ai_patient_result#json.dumps(ai_patient_result)
        db.add(patient)
        db.commit()
        db.refresh(patient)

        await websocket.send_json({
            "type": "result",
            "result": ai_patient_result,
            "patient_id": patient.id,
        })
        await websocket.close()

        #patient.result = patient.patient_result

        #return patient

    except WebSocketDisconnect:
        return
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        await websocket.close()







@app.websocket("/api/chat/ws")
async def chat_ws(websocket: WebSocket, db: Session = Depends(get_db)):
    print("Тестовое сообщение111111", file=sys.stdout)
    sys.stdout.flush()  # Принудительный сброс буфера
    await websocket.accept()
    try:
        # ждём JSON { patient_id: ... }
        data = await websocket.receive_json()
        patient_id = data.get("patient_id")
        text = data.get("text")
        if not patient_id:
            await websocket.send_json({"type": "error", "message": "patient_id is required"})
            await websocket.close()
            return
        if not text:
            await websocket.send_json({"type": "error", "message": "text is empty"})
            await websocket.close()
            return


        patient: Patient = db.query(Patient).get(patient_id)
        if not patient:
            await websocket.send_json({"type": "error", "message": "Пациент не найден"})
            await websocket.close()
            return

        await websocket.send_json({"type": "status", "message": "Запускаем анализ..."})

        history = patient.result

        # вызываем модель
        history = await call_model(
            #description=getattr(patient, "raw_description", "") or "не указан",
            #files_text=getattr(patient, "raw_files_text", "(файлы не прочитаны)"),
            description=text,
            files_text="",
            history=history,
            context=False,
            prompt=False
        )

        # сохраняем результат
        patient.result = json.dumps(history)
        db.commit()
        db.refresh(patient)

        await websocket.send_json({
            "type": "result",
            "result": history,
            "patient_id": patient.id,
        })
        await websocket.close()

    except WebSocketDisconnect:
        return
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        await websocket.close()


@app.websocket("/api/chat_public/ws")
async def chat_ws(websocket: WebSocket, db: Session = Depends(get_db)):
    print("Тестовое сообщение222222", file=sys.stdout)
    sys.stdout.flush()  # Принудительный сброс буфера
    await websocket.accept()
    try:
        # ждём JSON { patient_id: ... }
        data = await websocket.receive_json()
        patient_id = data.get("patient_id")
        text = data.get("text")
        if not patient_id:
            await websocket.send_json({"type": "error", "message": "patient_id is required"})
            await websocket.close()
            return
        if not text:
            await websocket.send_json({"type": "error", "message": "text is empty"})
            await websocket.close()
            return


        patient: Patient = db.query(Patient).get(patient_id)
        if not patient:
            await websocket.send_json({"type": "error", "message": "Пациент не найден"})
            await websocket.close()
            return

        await websocket.send_json({"type": "status", "message": "Запускаем анализ..."})

        history = patient.result

        # вызываем модель
        history = await call_model_help(
            user_content=text,
            history=history,
        )

        # сохраняем результат
        patient.result = json.dumps(history)
        db.commit()
        db.refresh(patient)

        await websocket.send_json({
            "type": "result",
            "result": history,
            "patient_id": patient.id,
        })
        await websocket.close()

    except WebSocketDisconnect:
        return
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        await websocket.close()

