# ==========================================
# 1. Python 표준 라이브러리
# ==========================================
import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import json
import math
import os
import random
import time
from typing import Dict, List, Optional
import httpx

# ==========================================
# 2. 서드파티 라이브러리
# ==========================================
import aiohttp
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
import dotenv
import httpx
import jinja2
from pandas import DataFrame
from pydantic import BaseModel, Field
import pyupbit
import redis.asyncio as aioredis  # Redis 비동기 모듈
import requests
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.middleware.sessions import SessionMiddleware
import websockets

# ==========================================
# 3. FastAPI 모듈
# ==========================================
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BB_PATTERNS_API_URL = "http://becog.iptime.org:8088/api/bb-patterns?limit=300"

async def fetch_bb_patterns_dict() -> dict:
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(BB_PATTERNS_API_URL)
            if resp.status_code == 200:
                data = resp.json()
                coins = data.get("coins", [])
                return {
                    c["market"].replace("KRW-", ""): c
                    for c in coins if "market" in c
                }
    except Exception as e:
        print(f"[fetch_bb_patterns_dict] 호출 실패: {e}")
    return {}

# ==========================================
# 4. 환경 변수 및 DB/Redis 설정
# ==========================================
dotenv.load_dotenv()
DATABASE_URL = os.getenv("dburl")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


# ★ Redis 원격 연결 (특수문자 에러 방지용 개별 변수 우선 파싱)
REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = int(os.getenv("REDIS_PORT", "56379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

if REDIS_HOST:
    redis_client = aioredis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        password=REDIS_PASSWORD,
        db=REDIS_DB,
        decode_responses=True,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
        retry_on_timeout=True
    )
else:
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_client = aioredis.from_url(
        REDIS_URL,
        decode_responses=True,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
        retry_on_timeout=True
    )


# ==========================================
# 4b. Redis 동기화 헬퍼 함수
# ==========================================
async def sync_mtsetup_to_redis(user_no: int, db: AsyncSession) -> bool:
    """DB에서 최신 mtSetup을 읽어와 Redis 캐시를 갱신하고 Pub/Sub 채널로 알림 전송"""
    try:
        sql = text("""
                   SELECT activeYN,
                          initAmt,
                          addAmt,
                          limitAmt,
                          minMargin,
                          maxMargin,
                          tickRate,
                          tickYN,
                          lcRate,
                          lcGap,
                          maxCoincnt,
                          martinYN,
                          stopYN,
                          stopAutoYN,
                          activeVer
                   FROM mtSetup
                   WHERE userNo = :userno
                     AND attrib NOT LIKE :attrib LIMIT 1
                   """)
        result = await db.execute(sql, {"userno": user_no, "attrib": "%XXX%"})
        row = result.fetchone()
        if not row:
            print(f"[REDIS][WARN] mtSetup 동기화 대상 없음 (userNo: {user_no})")
            return False

        setup_dict = dict(row._mapping)
        try:
            extra_raw = await redis_client.get(f"mtpond:extra_setup:{user_no}")
            if extra_raw:
                extra_data = json.loads(extra_raw)
                if isinstance(extra_data, dict):
                    setup_dict.update(extra_data)
        except Exception:
            pass
        redis_key = f"mtpond:setup:{user_no}"
        channel_name = f"mtpond:config_channel:{user_no}"

        # 캐시 갱신 후 봇 클라이언트들에게 변경을 알립니다.
        await redis_client.set(redis_key, json.dumps(setup_dict), ex=3600)
        await redis_client.publish(channel_name, "reload")
        print(f"[REDIS] mtSetup 동기화 완료 (userNo: {user_no})")
        return True
    except Exception as e:
        print(f"[REDIS][WARN] mtSetup 동기화 실패 (userNo: {user_no}): {e}")
        return False


async def sync_excoins_to_redis(user_no: int, db: AsyncSession):
    """DB에서 최신 제외 코인 목록을 읽어와 Redis Set 캐시를 갱신"""
    try:
        sql = text("SELECT DISTINCT market FROM exCoinlist WHERE userNo IN (0, :userno) AND attrib NOT LIKE :attrib")
        result = await db.execute(sql, {"userno": user_no, "attrib": "%XXX%"})
        rows = result.fetchall()
        ex_markets = {r[0] for r in rows if r and r[0]}
        ex_markets.update(await get_upbit_warning_markets())

        redis_key = f"mtpond:excoins:{user_no}"
        # 기존 Set 삭제 후 재등록
        await redis_client.delete(redis_key)
        if ex_markets:
            await redis_client.sadd(redis_key, *ex_markets)
            await redis_client.expire(redis_key, 3600)

        # 봇들에게 알림 전송
        channel_name = f"mtpond:config_channel:{user_no}"
        await redis_client.publish(channel_name, "reload_excoins")
        print(f"[REDIS] exCoins 동기화 완료: {ex_markets} (userNo: {user_no})")
    except Exception as e:
        print(f"[REDIS][WARN] exCoins 동기화 실패 (userNo: {user_no}): {e}")


UPBIT_WARNING_MARKETS_CACHE_KEY = "mtpond:upbit:warning_markets"
UPBIT_WARNING_MARKETS_CACHE_TTL = 60 * 60 * 48


async def fetch_upbit_warning_markets() -> List[str]:
    url = "https://api.upbit.com/v1/market/all"
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(url, params={"isDetails": "true"})
        response.raise_for_status()
        markets = response.json()

    if not isinstance(markets, list):
        raise ValueError("업비트 마켓 목록 응답 형식이 올바르지 않습니다.")

    return sorted({
        market["market"]
        for market in markets
        if isinstance(market, dict)
        and isinstance(market.get("market"), str)
        and market["market"].startswith("KRW-")
        and market.get("market_warning") == "CAUTION"
    })


async def get_upbit_warning_markets() -> List[str]:
    cached_markets = await redis_client.get(UPBIT_WARNING_MARKETS_CACHE_KEY)
    if cached_markets is not None:
        markets = json.loads(cached_markets)
        if not isinstance(markets, list) or not all(isinstance(market, str) for market in markets):
            raise ValueError("업비트 거래유의 종목 Redis 캐시 형식이 올바르지 않습니다.")
        return markets

    markets = await fetch_upbit_warning_markets()
    await redis_client.set(
        UPBIT_WARNING_MARKETS_CACHE_KEY,
        json.dumps(markets),
        ex=UPBIT_WARNING_MARKETS_CACHE_TTL,
    )
    return markets


async def job_refresh_upbit_warning_markets():
    lock_key = "lock:job_refresh_upbit_warning_markets"
    is_locked = await redis_client.set(lock_key, "locked", nx=True, ex=60)
    if not is_locked:
        print("[Scheduler] 업비트 거래유의 종목 갱신이 다른 프로세스에서 진행 중입니다.")
        return

    try:
        markets = await fetch_upbit_warning_markets()
        await redis_client.set(
            UPBIT_WARNING_MARKETS_CACHE_KEY,
            json.dumps(markets),
            ex=UPBIT_WARNING_MARKETS_CACHE_TTL,
        )
        print(f"[Scheduler] 업비트 거래유의 종목 갱신 완료: {markets}")
    except Exception as e:
        print(f"[Scheduler][WARN] 업비트 거래유의 종목 갱신 실패: {e}")


# ==========================================
# 5. 스케줄러 & Lifespan 정의
# ==========================================
scheduler = AsyncIOScheduler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler.add_job(
        job_collect_wallet_balances,
        trigger=CronTrigger(hour="0,3,6,9,12,15,18,21", minute=0),
        id="wallet_balance_collector",
        name="3시간마다 지갑 잔고 기록 (하루 8회)",
        replace_existing=True,
    )
    scheduler.add_job(
        job_refresh_upbit_warning_markets,
        trigger=CronTrigger(hour=0, minute=5),
        id="upbit_warning_markets_refresh",
        name="업비트 거래유의 종목 하루 1회 갱신",
        replace_existing=True,
    )
    scheduler.start()
    print("스케줄러 시작됨 (잔고 수집 및 업비트 거래유의 종목 일일 갱신)")

    # 서버 시작 직후 1회 실행 (분산 락 덕분에 4개 워커 중 1개만 실행됨)
    asyncio.create_task(job_collect_wallet_balances())
    asyncio.create_task(job_refresh_upbit_warning_markets())
    yield
    scheduler.shutdown()
    await redis_client.aclose()
    print("스케줄러 및 Redis 연결 종료됨")


app = FastAPI(lifespan=lifespan)

app.add_middleware(SessionMiddleware, secret_key="supersecretkey")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/sw.js", include_in_schema=False)
async def service_worker():
    """브라우저의 이전/자동 Service Worker(/sw.js) 요청에 대한 404 방지 및 안전 해제 응답"""
    js = (
        "self.addEventListener('install', () => self.skipWaiting());\n"
        "self.addEventListener('activate', (event) => {\n"
        "    event.waitUntil(self.registration.unregister());\n"
        "});\n"
    )
    return Response(content=js, media_type="application/javascript")


def format_currency(value):
    if isinstance(value, (int, float)):
        return "{:,.0f}".format(value)
    return value


templates.env.filters['currency'] = format_currency


class LossCutLogRequest(BaseModel):
    userNo: int = Field(gt=0)
    coinCode: Optional[str] = Field(default=None, max_length=20)
    losscutQty: Optional[float] = Field(default=None, allow_inf_nan=False)
    loscutPrice: Optional[float] = Field(default=None, allow_inf_nan=False)
    currentPrice: float = Field(gt=0, allow_inf_nan=False)
    lossRate: Optional[float] = Field(default=None, allow_inf_nan=False)
    losscutReason: Optional[str] = Field(default=None, max_length=100)


# ==========================================
# 6. 비즈니스 로직 및 헬퍼 함수
# ==========================================
def require_login(request: Request):
    user_no = request.session.get("user_No")
    if not user_no:
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/"},
            detail="세션이 만료되어 재로그인이 필요합니다."
        )
    return user_no


async def get_current_prices():
    server_url = "https://api.upbit.com"
    params = {"quote_currencies": "KRW"}
    async with httpx.AsyncClient() as client:
        res = await client.get(f"{server_url}/v1/ticker/all", params=params)
        data = res.json()
        result = []
        for item in data:
            market = item.get("market")
            trade_price = item.get("trade_price")
            if market and trade_price:
                result.append({"market": market, "trade_price": trade_price})
        return result


async def get_current_price(coink):
    url = "https://api.upbit.com/v1/ticker"
    params = {"markets": coink}
    async with httpx.AsyncClient() as client:
        res = await client.get(url, params=params)
        data = res.json()
        if data and isinstance(data, list):
            return data[0].get("trade_price")
        return None


async def selectUsers(uid: str, upw: str, db: AsyncSession):
    try:
        sql = text(
            "SELECT userNo, userName, serverNo, userRole, tradeCnt FROM traceUser WHERE userPasswd=password(:passwd) AND userId=:userid AND attrib NOT LIKE :xattr")
        result = await db.execute(sql, {"passwd": upw, "userid": uid, "xattr": "%XXXUP%"})
        row = result.fetchone()
        setkey = random.randint(100000, 999999) if row is not None else None
        return row, setkey
    except Exception as e:
        print('사용자 인증 오류:', e)
        return None, None


async def listUsers(db: AsyncSession):
    try:
        sql = text("SELECT * FROM traceUser WHERE attrib NOT LIKE :xattr")
        result = await db.execute(sql, {"xattr": "%XXXUP%"})
        return result.mappings().all()
    except Exception as e:
        print('사용자 목록 조회 오류:', e)
        return []


async def get_hotcoins(request, db: AsyncSession):
    try:
        query = text("SELECT * FROM orderbookAmt where dateTag = (select max(dateTag) from orderbookAmt)")
        result = await db.execute(query)
        return result.fetchall()
    except Exception as e:
        print("Hotcoins 조회 오류:", e)
        return []


async def get_hotamt(request, db: AsyncSession):
    try:
        query = text("select * from tradeAmt order by regDate desc limit 1")
        result = await db.execute(query)
        return result.fetchone()
    except Exception as e:
        print("Hotamt 조회 오류:", e)
        return None


async def detailuser(uno: int, db: AsyncSession):
    try:
        sql = text("SELECT * FROM traceUser WHERE userNo = :userno and attrib NOT LIKE :xattr")
        result = await db.execute(sql, {"userno": uno, "xattr": "%XXXUP%"})
        return result.fetchone()
    except Exception as e:
        print('사용자 세부정보 조회 오류:', e)
        return None


async def get_onoff(uno: int, db: AsyncSession):
    try:
        sql = text("SELECT activeYN FROM mtSetup WHERE userNo = :userno and attrib NOT LIKE :xattr")
        result = await db.execute(sql, {"userno": uno, "xattr": "%XXX%"})
        return result.fetchone()
    except Exception as e:
        print('ON/OFF 상태 조회 오류:', e)
        return None


async def setKeys(uno: int, setkey: str, db: AsyncSession):
    try:
        sql = text("UPDATE traceUser SET setupKey = :setk, lastLogin = now() where userNo=:userno")
        await db.execute(sql, {"userno": uno, "setk": setkey})
        await db.commit()
        return True
    except Exception as e:
        print('setupKey 저장 오류:', e)
        return False


async def check_setkey(uno: int, setkey: str, db: AsyncSession):
    try:
        sql = text("SELECT userNo FROM traceUser WHERE userNo=:userno and setupKey=:setkey and attrib not like :xattr")
        result = await db.execute(sql, {"userno": uno, "setkey": setkey, "xattr": "%XXXUP%"})
        row = result.fetchone()
        return bool(row and row[0] == uno)
    except Exception as e:
        print("코드 체크 에러:", e)
        return False


async def get_userdetail(uno: int, setkey: str, db: AsyncSession):
    try:
        sql = text("SELECT * FROM traceUser WHERE userNo=:userno and setupKey=:setkey and attrib not like :xattr")
        result = await db.execute(sql, {"userno": uno, "setkey": setkey, "xattr": "%XXXUP%"})
        row = result.fetchone()
        return row if (row and row[0] == uno) else False
    except Exception as e:
        print("유저정보 취득 에러:", e)
        return False


async def getKeys(uno: int, setkey: str, db: AsyncSession):
    try:
        sql = text(
            "SELECT apiKey1, apiKey2 FROM traceUser WHERE setupKey=:setk AND userNo=:userno and attrib not like :xattr")
        result = await db.execute(sql, {"setk": setkey, "userno": uno, "xattr": "%XXXUP%"})
        keys = result.fetchone()
        if keys:
            return keys[0], keys[1]
        return None, None
    except Exception as e:
        print('키 로드 오류:', e)
        return None, None


async def api_getKeys(uno: int, db: AsyncSession):
    try:
        sql = text("SELECT apiKey1, apiKey2 FROM traceUser WHERE userNo=:userno and attrib not like :xattr")
        result = await db.execute(sql, {"userno": uno, "xattr": "%XXXUP%"})
        keys = result.fetchone()
        if keys:
            return keys[0], keys[1]
        return None, None
    except Exception as e:
        print('키 로드 오류:', e)
        return None, None


async def checkwallet(uno: int, setkey: str, db: AsyncSession):
    try:
        key1, key2 = await getKeys(uno, setkey, db)
        if not key1 or not key2:
            key1, key2 = await api_getKeys(uno, db)
        if not key1 or not key2:
            return []
        upbit = pyupbit.Upbit(key1.strip(), key2.strip())
        balances = await asyncio.to_thread(upbit.get_balances)
        return balances if isinstance(balances, list) else []
    except Exception as e:
        print("지갑 불러오기 에러:", e)
        return []


async def api_checkwallet(uno: int, db: AsyncSession):
    try:
        key1, key2 = await api_getKeys(uno, db)
        if not key1 or not key2:
            return []
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.get_balances)
    except Exception as e:
        print(f"지갑 불러오기 에러 (uno: {uno}):", e)
        return []


async def clearcache(db: AsyncSession):
    try:
        await db.execute(text("RESET QUERY CACHE"))
        await db.commit()
        return True
    except Exception as e:
        print("Clear Cache Error:", e)
        return False


async def buycoinmarket(uno: int, coink: str, setkey: str, amt: float, db: AsyncSession):
    try:
        key1, key2 = await getKeys(uno, setkey, db)
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.buy_market_order, coink, amt)
    except Exception as e:
        print("시장가 구매 에러:", e)
        return False


async def api_buycoinmarket(uno: int, coink: str, amt: float, db: AsyncSession):
    try:
        key1, key2 = await api_getKeys(uno, db)
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.buy_market_order, coink, amt)
    except Exception as e:
        print("시장가 구매 에러:", e)
        return False


async def sellcoinpercent(uno: int, coink: str, setkey: str, volm: float, db: AsyncSession):
    try:
        key1, key2 = await getKeys(uno, setkey, db)
        upbit = pyupbit.Upbit(key1, key2)
        walt = await asyncio.to_thread(upbit.get_balances)
        crp = await asyncio.to_thread(pyupbit.get_current_price, coink)
        currency_target = coink.split('-')[1]
        for coin in walt:
            if coin.get('currency') == currency_target:
                if float(coin.get('balance', 0)) * float(crp) < 5000:
                    return await asyncio.to_thread(upbit.buy_market_order, coink, 5000)
                else:
                    return await asyncio.to_thread(upbit.sell_market_order, coink, volm)
        return False
    except Exception as e:
        print("시장가 매도 에러:", e)
        return False


async def api_sellcoinpercent(uno: int, coink: str, volm: float, db: AsyncSession):
    try:
        key1, key2 = await api_getKeys(uno, db)
        upbit = pyupbit.Upbit(key1, key2)
        walt = await asyncio.to_thread(upbit.get_balances)
        crp = await asyncio.to_thread(pyupbit.get_current_price, coink)
        currency_target = coink.split('-')[1]
        for coin in walt:
            if coin.get('currency') == currency_target:
                if float(coin.get('balance', 0)) * float(crp) < 5000:
                    return await asyncio.to_thread(upbit.buy_market_order, coink, 5000)
                else:
                    return await asyncio.to_thread(upbit.sell_market_order, coink, volm)
        return False
    except Exception as e:
        print("시장가 매도 에러:", e)
        return False


async def cancelorder(uno: int, setkey: str, uuid: str, db: AsyncSession):
    try:
        key1, key2 = await getKeys(uno, setkey, db)
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.cancel_order, uuid)
    except Exception as e:
        print("거래 취소 에러:", e)
        return False


async def api_cancelorder(uno: int, uuid: str, db: AsyncSession):
    try:
        key1, key2 = await api_getKeys(uno, db)
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.cancel_order, uuid)
    except Exception as e:
        print("거래 취소 에러:", e)
        return False


async def tradedcoins(uno: int, db: AsyncSession):
    try:
        sql = text(
            "select distinct bidCoin from traceSetup where userNo=:userno and attrib not like :xattr order by bidCoin asc")
        rows = await db.execute(sql, {"userno": uno, "xattr": "%XXXUP%"})
        return [list(r) for r in rows.fetchall()]
    except Exception as e:
        print("거래 코인 목록 조회 에러:", e)
        return []


async def get_tradelogupbit(coink: str, userno: int, setkey: str, db: AsyncSession):
    try:
        key1, key2 = await getKeys(userno, setkey, db)
        upbit = pyupbit.Upbit(key1, key2)
        return await asyncio.to_thread(upbit.get_order, coink, state="done")
    except Exception as e:
        print("거래이력 불러오기 에러:", e)
        return []


async def get_orderlist(userno: int, setkey: str, slot: int, db: AsyncSession):
    try:
        key1, key2 = await getKeys(userno, setkey, db)
        upbit = pyupbit.Upbit(key1, key2)
        setups = await getsetups(userno, slot, db)
        orders = []
        for setup in setups:
            coink = setup[6]
            order = await asyncio.to_thread(upbit.get_order, coink)
            if order and isinstance(order, list):
                orders.extend(order)
        return orders
    except Exception as e:
        print("주문내용 불러오기 에러:", e)
        return []


async def _fetch_upbit_open_orders(key1: Optional[str], key2: Optional[str]) -> list:
    """업비트 전체 미체결 주문(state=wait)을 단 1회 비동기 호출로 조회합니다."""
    if not key1 or not key2:
        return []
    try:
        upbit = pyupbit.Upbit(key1.strip(), key2.strip())
        query = {"state": "wait", "page": 1, "limit": 100, "order_by": "desc"}
        headers = upbit._request_headers(query)
        async with httpx.AsyncClient(timeout=8.0) as client:
            res = await client.get("https://api.upbit.com/v1/orders", headers=headers, params=query)
            if res.status_code != 200:
                print(f"업비트 미체결 주문 조회 실패 ({res.status_code}): {res.text}")
                return []
            data = res.json()
            return data if isinstance(data, list) else []
    except Exception as e:
        print("업비트 미체결 주문 조회 예외:", e)
        return []


def _build_active_coins(balances: list, cprices: list) -> list:
    """지갑 잔고 중 KRW를 제외한 거래중 보유 코인 목록과 평가손익을 계산합니다."""
    if not isinstance(balances, list):
        return []
    price_map = {p["market"]: float(p["trade_price"]) for p in (cprices or []) if p.get("market") and p.get("trade_price")}
    active_coins = []
    for item in balances:
        currency = item.get("currency")
        if not currency or currency == "KRW":
            continue
        market = f"KRW-{currency}"
        if market not in price_map:
            continue
        try:
            bal = float(item.get("balance") or 0)
            locked = float(item.get("locked") or 0)
            total_qty = bal + locked
            avg_price = float(item.get("avg_buy_price") or 0)
        except (TypeError, ValueError):
            continue
        if total_qty <= 0 or avg_price <= 0:
            continue
        cur_price = price_map[market]
        buy_amt = total_qty * avg_price
        eval_amt = total_qty * cur_price
        if eval_amt < 1000:
            continue
        pnl_rate = ((cur_price - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0
        active_coins.append({
            "market": market,
            "currency": currency,
            "balance": bal,
            "locked": locked,
            "total_qty": total_qty,
            "avg_buy_price": avg_price,
            "cur_price": cur_price,
            "buy_amt": buy_amt,
            "eval_amt": eval_amt,
            "pnl_rate": round(pnl_rate, 2),
        })
    active_coins.sort(key=lambda x: x["eval_amt"], reverse=True)
    return active_coins


async def get_mtorderlist(userno: int, setkey: str, db: AsyncSession):
    try:
        key1, key2 = await getKeys(userno, setkey, db)
        if not key1 or not key2:
            key1, key2 = await api_getKeys(userno, db)
        return await _fetch_upbit_open_orders(key1, key2)
    except Exception as e:
        print("mt주문내용 불러오기 에러:", e)
        return []


async def api_mtorderlist(userno: int, db: AsyncSession):
    try:
        key1, key2 = await api_getKeys(userno, db)
        return await _fetch_upbit_open_orders(key1, key2)
    except Exception as e:
        print("mt주문내용 불러오기 에러:", e)
        return []


async def getsetups(uno: int, slotno: int, db: AsyncSession):
    try:
        if slotno == 0:
            sql = text("select * from traceSetup where userNo=:userno and attrib not like :xatts")
            rows = await db.execute(sql, {"userno": uno, "xatts": '%XXXUP%'})
        else:
            sql = text("select * from traceSetup where userNo=:userno and slot = :slot and attrib not like :xattr")
            rows = await db.execute(sql, {"userno": uno, "slot": slotno, "xattr": '%XXXUP%'})
        return list(rows.fetchall())
    except Exception as e:
        print('설정 불러오기 오류:', e)
        return []


async def get_mtsetups(uno: int, db: AsyncSession):
    try:
        sql = text("select * from mtSetup where userNo=:userno and attrib not like :xatts")
        rows = await db.execute(sql, {"userno": uno, "xatts": '%XXXUP%'})
        return [dict(row._mapping) for row in rows.fetchall()]
    except Exception as e:
        print('설정 불러오기 오류:', e)
        return []


async def setonoffs(setno: int, yesno: str, db: AsyncSession):
    try:
        sql = text("UPDATE mtPondSetup SET activeYN = :yesno where setupNo=:setno AND attrib not like :xattr")
        await db.execute(sql, {"setno": setno, "yesno": yesno, "xattr": '%XXXUP%'})
        await db.commit()
    except Exception as e:
        print('거래 ON/OFF 오류:', e)


async def setonoff(uno: int, yesno: str, db: AsyncSession) -> Optional[bool]:
    sql = text("UPDATE mtSetup SET activeYN = :yesno where userNo=:userno AND attrib not like :xattr")
    result = await db.execute(sql, {"userno": uno, "yesno": yesno, "xattr": '%XXXUP%'})
    if result.rowcount == 0:
        existing_setup = await db.execute(
            text("SELECT 1 FROM mtSetup WHERE userNo = :userno AND attrib NOT LIKE :xattr LIMIT 1"),
            {"userno": uno, "xattr": "%XXXUP%"}
        )
        if existing_setup.fetchone() is None:
            return None
    await db.commit()
    # 봇 컨트롤러가 즉각 감지할 수 있도록 mtpond:status 키도 함께 갱신
    try:
        await redis_client.set(f"mtpond:status:{uno}", "ON" if yesno == "Y" else "OFF", ex=3600)
    except Exception as e:
        print(f"[REDIS][WARN] mtpond:status 키 설정 실패: {e}")
    return await sync_mtsetup_to_redis(uno, db)


async def get_trsetups(uno: int, db: AsyncSession):
    try:
        query = text("SELECT * FROM polarisSets where userNo = :uno and attrib not like :attxx")
        result = await db.execute(query, {"uno": uno, "attxx": "%XXX%"})
        mysetups = result.fetchall()
        return [
            {
                "setupNo": setup[0],
                "coinName": setup[2],
                "stepAmt": setup[3],
                "tradeType": setup[4],
                "maxAmt": setup[5],
                "useYN": setup[6],
            }
            for setup in mysetups
        ]
    except Exception as e:
        print("Get Setup Error:", e)
        return []


async def setautostop(sno: int, yesno: str, db: AsyncSession):
    try:
        sql = text("UPDATE traceSetup SET doubleYN = :yesno where setupNo=:sno")
        await db.execute(sql, {"sno": sno, "yesno": yesno})
        await db.commit()
    except Exception as e:
        print('자동 멈춤 설정 오류:', e)


async def setlconoff(setno: int, lcrate: float, yesno: str, db: AsyncSession):
    try:
        sql = text("UPDATE mtPondSetup SET losscut = :lcrate, lcYN = :yesno where setupNo=:setno")
        await db.execute(sql, {"lcrate": lcrate, "yesno": yesno, "setno": setno})
        await db.commit()
    except Exception as e:
        print('손절 설정 오류:', e)


async def selectsetlist(db: AsyncSession):
    try:
        sql = text("SELECT * FROM traceSets WHERE useYN = :useyn and attrib NOT LIKE :xattr")
        rows = await db.execute(sql, {"useyn": "Y", "xattr": "%XXXUP%"})
        return rows.fetchall()
    except Exception as e:
        print('트레이딩 설정 목록 오류:', e)
        return []


async def erasebid(uno: int, setkey: str, tabindex: int, db: AsyncSession):
    try:
        sql = text("update traceSetup set attrib=:xattr where userNo=:userno and slot = :slot")
        await db.execute(sql, {"xattr": "XXXUPXXXUPXXXUP", "userno": uno, "slot": tabindex})
        await db.commit()
        return True
    except Exception as e:
        return False


async def erasemtpondsetup(uno: int, setkey: str, db: AsyncSession):
    try:
        sql = text("update mtSetup set attrib=:xattr where userNo=:userno")
        await db.execute(sql, {"xattr": "XXXUPXXXUP", "userno": uno})
        await db.commit()
        return True
    except Exception as e:
        return False


async def update_userdtl(uno: int, key1: str, key2: str, svrno: int, db: AsyncSession):
    try:
        sql = text("update traceUser set apiKey1 = :key1, apiKey2 = :key2, serverNo = :svrno where userNo=:userno")
        await db.execute(sql, {"key1": key1, "key2": key2, "svrno": svrno, "userno": uno})
        await db.commit()
        return True
    except Exception as e:
        return False


async def setupbid(uno, setkey, initbid, bidstep, bidrate, askrate, coinn, svrno, tradeset, holdNo, doubleYN, limitamt,
                   limityn, slot, db: AsyncSession):
    if await check_setkey(uno, setkey, db):
        try:
            sql = text("""
                       insert into traceSetup
                       (userNo, initAsset, bidInterval, bidRate, askrate, bidCoin, custKey, serverNo, holdNo, doubleYN,
                        limitAmt, limitYN, slot, regDate)
                       VALUES (:uno, :initbid, :bidstep, :bidrate, :askrate, :coinn, :tradeset, :svrno, :holdNo,
                               :doubleYN, :limitamt, :limityn, :slot, now())
                       """)
            await db.execute(sql, {
                "uno": uno, "initbid": initbid, "bidstep": bidstep,
                "bidrate": bidrate, "askrate": askrate, "coinn": coinn,
                "tradeset": tradeset, "svrno": svrno, "holdNo": holdNo,
                "doubleYN": doubleYN, "limitamt": limitamt, "limityn": limityn, "slot": slot,
            })
            await db.commit()
            return True
        except Exception as e:
            print('트레이딩 설정 저장 오류:', e)
    return False


async def setupmymtpondset(uno, setkey, initbid, addbid, limitbid, minmargin, cutrate, activever, db: AsyncSession, maxcoincnt: int = 5):
    if await check_setkey(uno, setkey, db):
        try:
            sql = text("""
                       insert into mtSetup (userNo, initAmt, addAmt, limitAmt, minMargin, lcRate, activeVer, maxCoincnt)
                       VALUES (:userNo, :iniBid, :addBid, :limitBid, :minMargin, :losscut, :activeVer, :maxCoincnt)
                       """)
            await db.execute(sql, {
                "userNo": uno, "iniBid": initbid, "addBid": addbid, "limitBid": limitbid, "minMargin": minmargin,
                "losscut": cutrate, "activeVer": activever, "maxCoincnt": maxcoincnt
            })
            await db.commit()
            return await sync_mtsetup_to_redis(uno, db)
        except Exception as e:
            print('mtPond 트레이딩 설정 저장 오류:', e)
    return False


async def editbidsetup(sno, uno, setkey, initbid, bidstep, bidrate, askrate, coinn, svrno, tradeset, holdNo, doubleYN,
                       limitamt, limityn, slot, db: AsyncSession):
    if await check_setkey(uno, setkey, db):
        try:
            await db.execute(text("update traceSetup set attrib=:xattr where setupNo=:sno"),
                             {"sno": sno, "xattr": "XXXUPXXXUPXXXUP"})
            sql = text("""
                       insert into traceSetup
                       (userNo, initAsset, bidInterval, bidRate, askrate, bidCoin, custKey, serverNo, holdNo, doubleYN,
                        limitAmt, limitYN, slot, regDate)
                       VALUES (:uno, :initbid, :bidstep, :bidrate, :askrate, :coinn, :tradeset, :svrno, :holdNo,
                               :doubleYN, :limitamt, :limityn, :slot, now())
                       """)
            await db.execute(sql, {
                "uno": uno, "initbid": initbid, "bidstep": bidstep,
                "bidrate": bidrate, "askrate": askrate, "coinn": coinn,
                "tradeset": tradeset, "svrno": svrno, "holdNo": holdNo,
                "doubleYN": doubleYN, "limitamt": limitamt, "limityn": limityn, "slot": slot,
            })
            await db.commit()
            return True
        except Exception as e:
            print('설정 수정 오류:', e)
    return False


# ==========================================
# 7. 주기적 백그라운드 태스크
# ==========================================
# ==========================================
# 7. 주기적 백그라운드 태스크
# ==========================================
async def job_collect_wallet_balances():
    # 3시간 주기 실행 시, 워커 간 중복 실행 방지를 위한 Redis 분산 락
    lock_key = "lock:job_collect_wallet_balances"

    # nx=True(키가 없을 때만 설정), ex=180(180초 후 자동 만료)
    # 다른 워커 프로세스가 동시에 실행하려 해도 락 획득 실패 시 바로 종료됩니다.
    is_locked = await redis_client.set(lock_key, "locked", nx=True, ex=180)
    if not is_locked:
        print("[Scheduler] 이미 다른 프로세스에서 잔고 수집 작업이 진행 중입니다. 작업을 건너뜁니다.")
        return

    now = datetime.now()
    print(f"[{now}] === 지갑 잔고 스케줄러 수집 시작 ===")

    try:
        async with AsyncSessionLocal() as db:
            users = await listUsers(db)
            if not users:
                print("수집 대상 사용자가 없습니다.")
                return

            insert_sql = text("""
                              INSERT INTO walletBalance (userNo, timeStamp, balanceKRW, totalKRW, attrib)
                              VALUES (:userNo, :timeStamp, :balanceKRW, :totalKRW, :attrib)
                              """)

            for user in users:
                user_no = user.get("userNo")
                if not user_no:
                    continue

                balances = await api_checkwallet(user_no, db)
                if not balances or not isinstance(balances, list):
                    continue

                balance_krw = 0.0
                coin_buy_total = 0.0

                for item in balances:
                    currency = item.get("currency", "")
                    balance = float(item.get("balance", 0.0))
                    locked = float(item.get("locked", 0.0))
                    avg_buy_price = float(item.get("avg_buy_price", 0.0))

                    if currency == "KRW":
                        balance_krw += (balance + locked)
                    else:
                        coin_buy_total += (balance + locked) * avg_buy_price

                total_krw = balance_krw + coin_buy_total

                try:
                    await db.execute(
                        insert_sql,
                        {
                            "userNo": user_no,
                            "timeStamp": now,
                            "balanceKRW": round(balance_krw, 2),
                            "totalKRW": round(total_krw, 2),
                            "attrib": "1000010000",
                        },
                    )
                    await db.commit()
                    print(f"[userNo: {user_no}] 저장 완료 - 원화: {balance_krw:,.0f}원 | 총 매수금액: {total_krw:,.0f}원")
                except Exception as e:
                    await db.rollback()
                    print(f"[userNo: {user_no}] DB 저장 실패:", e)

                await asyncio.sleep(0.2)

        print(f"[{datetime.now()}] === 지갑 잔고 스케줄러 수집 완료 ===")
    except Exception as ex:
        print("[Scheduler] 잔고 수집 작업 중 예외 발생:", ex)


# ==========================================
# 8. WebSockets
# ==========================================
async def upbit_ws_price_stream(markets: list):
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_data = [{"ticket": "test"}, {"type": "ticker", "codes": markets, "isOnlyRealtime": True}]
    async with websockets.connect(uri, ping_interval=60) as websocket:
        await websocket.send(json.dumps(subscribe_data))
        while True:
            data = await websocket.recv()
            parsed = json.loads(data)
            yield parsed.get('code'), parsed.get('trade_price'), parsed.get('change')


@app.websocket("/ws/coinprice")
async def coin_price_ws(websocket: WebSocket):
    await websocket.accept()
    coins = websocket.query_params.get("coins", "")
    coin_list = coins.split(",") if coins else []
    try:
        async for market, current_price, change in upbit_ws_price_stream(coin_list):
            await websocket.send_json({"market": market, "current_price": current_price, "change": change})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("WebSocket Price Error:", e)


async def upbit_ws_orderbook_stream(markets: list):
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_data = [{"ticket": "test"}, {"type": "orderbook", "codes": markets, "isOnlyRealtime": True}]
    async with websockets.connect(uri, ping_interval=60) as websocket:
        await websocket.send(json.dumps(subscribe_data))
        while True:
            data = await websocket.recv()
            parsed = json.loads(data)
            if parsed.get("type") == "orderbook":
                yield {
                    "market": parsed.get("code"),
                    "orderbook_units": parsed.get("orderbook_units")
                }


@app.websocket("/ws/orderbook")
async def coin_orderbook_ws(websocket: WebSocket):
    await websocket.accept()
    coins = websocket.query_params.get("coins", "")
    coin_list = coins.split(",") if coins else []
    try:
        async for ob_data in upbit_ws_orderbook_stream(coin_list):
            await websocket.send_json(ob_data)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("WebSocket Orderbook Error:", e)


async def upbit_ws_trade_stream(markets: list):
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_data = [{"ticket": "test"}, {"type": "trade", "codes": markets, "isOnlyRealtime": True}]
    async with websockets.connect(uri, ping_interval=60) as websocket:
        await websocket.send(json.dumps(subscribe_data))
        while True:
            data = await websocket.recv()
            parsed = json.loads(data)
            if parsed.get("type") == "trade":
                yield {
                    "market": parsed.get("code"),
                    "trade_price": parsed.get("trade_price"),
                    "trade_volume": parsed.get("trade_volume"),
                    "ask_bid": parsed.get("ask_bid"),
                    "trade_time": parsed.get("trade_time"),
                    "trade_timestamp": parsed.get("trade_timestamp")
                }


@app.websocket("/ws/trade")
async def coin_trade_ws(websocket: WebSocket):
    await websocket.accept()
    coins = websocket.query_params.get("coins", "")
    coin_list = coins.split(",") if coins else []
    try:
        async for trade_data in upbit_ws_trade_stream(coin_list):
            await websocket.send_json(trade_data)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("WebSocket Trade Error:", e)


# ==========================================
# 9. 라우트 핸들러 (Routes)
# ==========================================
@app.get("/")
async def root(request: Request):
    return templates.TemplateResponse("/login/login.html", {"request": request})


@app.post("/loginchk")
async def login(
        request: Request,
        uid: str = Form(...),
        upw: str = Form(...),
        db: AsyncSession = Depends(get_db)
):
    user_row, setkey = await selectUsers(uid, upw, db)
    if not user_row or not setkey:
        return templates.TemplateResponse("login/login.html", {"request": request, "error": "Invalid credentials"})

    await setKeys(user_row[0], setkey, db)
    request.session["user_No"] = user_row[0]
    request.session["user_Id"] = uid.strip()
    request.session["user_Name"] = user_row[1]
    request.session["server_No"] = user_row[2]
    request.session["user_Role"] = user_row[3]
    request.session["License"] = user_row[4]
    request.session["setKey"] = setkey
    return RedirectResponse(url="/market-home", status_code=303)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/")


@app.get("/market-home")
async def market_home(request: Request, user_session: int = Depends(require_login)):
    return templates.TemplateResponse("/trade/market_home.html", {
        "request": request,
        "user_No": user_session,
        "user_Name": request.session.get("user_Name"),
        "setkey": request.session.get("setKey"),
    })


@app.get("/api/market/krw-btc-candles")
async def get_krw_btc_candles(user_session: int = Depends(require_login)):
    url = "https://api.upbit.com/v1/candles/minutes/1"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(url, params={"market": "KRW-BTC", "count": 60})
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="업비트 KRW-BTC 시세를 불러오지 못했습니다.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="업비트 KRW-BTC 시세 응답을 읽을 수 없습니다.",
        ) from exc

    if not isinstance(data, list):
        raise HTTPException(status_code=502, detail="업비트 KRW-BTC 시세 응답이 올바르지 않습니다.")

    candles = [
        {"time": item["candle_date_time_kst"], "price": item["trade_price"]}
        for item in reversed(data)
        if isinstance(item, dict)
        and isinstance(item.get("candle_date_time_kst"), str)
        and isinstance(item.get("trade_price"), (int, float))
    ]
    if not candles:
        raise HTTPException(status_code=502, detail="업비트 KRW-BTC 시세 데이터가 없습니다.")
    return candles


@app.get("/hotcoin_list/{uno}")
async def hotcoinlist(request: Request, uno: int, user_session: int = Depends(require_login),
                      db: AsyncSession = Depends(get_db)):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    usern = request.session.get("user_Name")
    setkey = request.session.get("setKey")
    try:
        orderbooks = await get_hotcoins(request, db)
        hotamt = await get_hotamt(request, db)
        gettime = orderbooks[0][8] if orderbooks else datetime.now()
        diff = datetime.now() - gettime
        days = diff.days
        hours = diff.seconds // 3600
        minutes = (diff.seconds % 3600) // 60
        seconds = diff.seconds % 60
        time_diff = f"{days}일 {hours}시간 {minutes}분 {seconds}초"
        is_reloadable = "Y" if diff.total_seconds() > 10800 else "N"
        trsetups = await get_trsetups(uno, db)
        return templates.TemplateResponse(
            "/trade/hotcoinlist.html",
            {
                "request": request,
                "userNo": uno,
                "user_No": uno,
                "userName": usern,
                "setkey": setkey,
                "orderbooks": orderbooks,
                "time_diff": time_diff,
                "trsetups": trsetups,
                "reloadable": is_reloadable,
                "hotamt": hotamt,
            }
        )
    except Exception as e:
        print("Hotcoin view error:", e)
        return RedirectResponse(url="/", status_code=303)


@app.get("/balance/{uno}")
async def my_balance(request: Request, uno: int, user_session: int = Depends(require_login),
                     db: AsyncSession = Depends(get_db)):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)
    setKey = request.session.get("setKey")
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    userLicense = request.session.get("License")
    mycoins = await checkwallet(uno, setKey, db)
    cprices = await get_current_prices()
    bb_patterns = await fetch_bb_patterns_dict()

    return templates.TemplateResponse(
        "wallet/mywallet.html",
        {
            "request": request,
            "user_No": uno,
            "user_Name": userName,
            "user_Role": userRole,
            "setkey": setKey,
            "license": userLicense,
            "mycoins": mycoins,
            "myavgp": None,
            "cuprices": cprices,
            "bb_patterns": bb_patterns  # 템플릿으로 전달
        }
    )


@app.get("/losscutlog/{userno}")
async def losscut_log_page(
        request: Request,
        userno: int,
        user_session: int = Depends(require_login)
):
    if userno != user_session:
        return RedirectResponse(url="/", status_code=303)

    return templates.TemplateResponse(
        "/trade/losscutlog.html",
        {
            "request": request,
            "user_No": userno,
            "user_Name": request.session.get("user_Name"),
            "user_Role": request.session.get("user_Role"),
            "setkey": request.session.get("setKey"),
            "today": date.today().isoformat(),
        }
    )


@app.post("/tradebuymarket/{uno}/{setkey}/{coinn}/{costk}")
async def tradebuymarket(request: Request, uno: int, setkey: str, coinn: str, costk: float,
                         user_session: int = Depends(require_login), db: AsyncSession = Depends(get_db)):
    if uno != user_session or str(request.session.get("setKey")) != str(setkey):
        return JSONResponse({"success": False, "message": "권한이 없습니다.", "redirect": "/"})
    coink = "KRW-" + coinn
    butm = await buycoinmarket(uno, coink, setkey, costk, db)
    return JSONResponse({"success": bool(butm), "redirect": f"/balance/{uno}"})


@app.post("/tradesellmarket/{uno}/{setkey}/{coinn}/{volm}")
async def tradesellmarket(request: Request, uno: int, setkey: str, coinn: str, volm: float,
                          user_session: int = Depends(require_login), db: AsyncSession = Depends(get_db)):
    if uno != user_session or str(request.session.get("setKey")) != str(setkey):
        return JSONResponse({"success": False, "message": "권한이 없습니다.", "redirect": "/"})
    coink = "KRW-" + coinn
    sellm = await sellcoinpercent(uno, coink, setkey, volm, db)
    return JSONResponse({"success": bool(sellm), "redirect": f"/balance/{uno}"})


@app.get('/tradedetail/{userno}/{setkey}')
async def tradedetail(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    trcoins = await tradedcoins(userno, db)
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/mytradingresult.html', {
        "request": request, "coinlist": coinlist, "trcoins": trcoins,
        "user_No": userno, "user_Name": userName, "user_Role": userRole,
        "setkey": setkey, "reqitems": [], "dates": []
    })


@app.get('/tradedetails/{userno}/{setkey}/{coink}')
async def tradedetails(request: Request, userno: int, setkey: str, coink: str, db: AsyncSession = Depends(get_db)):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    trcoins = await tradedcoins(userno, db)
    trlogs = await get_tradelogupbit(coink, userno, setkey, db)
    dates = sorted(list({item['created_at'][:10] for item in trlogs if 'created_at' in item}), reverse=True)
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/mytradingresult.html', {
        "request": request, "coinlist": coinlist, "trcoins": trcoins,
        "user_No": userno, "user_Name": userName, "user_Role": userRole,
        "setkey": setkey, "reqitems": trlogs, "dates": dates, "coink": coink
    })


@app.get('/tradetrend/{userno}/{setkey}')
async def tradetrend(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    trcoins = await tradedcoins(userno, db)
    mycoins = await checkwallet(userno, setkey, db)
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/mytradingtrend.html', {
        "request": request, "trcoins": trcoins, "user_No": userno,
        "user_Name": userName, "user_Role": userRole, "setkey": setkey, "mycoins": mycoins
    })


@app.get('/upbittradetrend/{userno}/{setkey}')
async def upbittradetrend(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    hotcoins = await get_hotcoins(request, db)
    trcoins = [row[3] for row in hotcoins]
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/upbittradingtrend.html', {
        "request": request, "trcoins": trcoins, "user_No": userno,
        "user_Name": userName, "user_Role": userRole, "setkey": setkey
    })


@app.get('/settletrend/{userno}/{setkey}')
async def settletrend(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    trcoins = await tradedcoins(userno, db)
    mycoins = await checkwallet(userno, setkey, db)
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/mysettletrend.html', {
        "request": request, "trcoins": trcoins, "user_No": userno,
        "user_Name": userName, "user_Role": userRole, "setkey": setkey, "mycoins": mycoins
    })


@app.get('/upbitsettletrend/{userno}/{setkey}')
async def upbitsettletrend(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    hotcoins = await get_hotcoins(request, db)
    trcoins = [row[3] for row in hotcoins]
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    return templates.TemplateResponse('./trade/upbitsettletrend.html', {
        "request": request, "trcoins": trcoins, "user_No": userno,
        "user_Name": userName, "user_Role": userRole, "setkey": setkey
    })


@app.get('/userEdit/{userno}/{setkey}')
async def useredit(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    userdtl = await get_userdetail(userno, setkey, db)
    return templates.TemplateResponse('./login/userDtl.html', {
        "request": request, "user_No": userno, "user_Name": userName,
        "user_Role": userRole, "setkey": setkey, "userdtl": userdtl
    })


@app.get('/rest_getwallet/{userno}/{setkey}')
async def restgetwallet(userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    mycoins = await checkwallet(userno, setkey, db)
    return JSONResponse({"success": True, "data": mycoins})


@app.get('/mytradestat/{userno}/{setkey}/{slot}')
async def mytradestat(request: Request, userno: int, setkey: str, slot: int, user_session: int = Depends(require_login),
                      db: AsyncSession = Depends(get_db)):
    setups = await getsetups(userno, slot, db)
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    userLicense = request.session.get("License")
    mycoins = await checkwallet(userno, setkey, db)
    orderlist = await get_orderlist(userno, setkey, slot, db)
    return templates.TemplateResponse('/trade/mytrademain.html', {
        "request": request, "setups": setups, "user_No": userno, "user_Name": userName,
        "user_Role": userRole, "setkey": setkey, "license": userLicense, "mycoins": mycoins,
        "slot": slot, "orderlist": orderlist
    })


@app.get('/mymtpondstat/{userno}/{setkey}')
async def mymtpondstat(request: Request, userno: int, setkey: str, user_session: int = Depends(require_login),
                       db: AsyncSession = Depends(get_db)):
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    userLicense = request.session.get("License")
    onoffstat = await get_onoff(userno, db)
    mysettings = await get_mtsetups(userno, db)
    active_version = mysettings[0].get("activeVer") if mysettings else None
    losscut_enabled = mysettings[0].get("stopYN") == "Y" if mysettings else False
    martin_enabled = mysettings[0].get("martinYN") == "Y" if mysettings else False
    mycoins = await checkwallet(userno, setkey, db)
    myorders = await get_mtorderlist(userno, setkey, db)
    try:
        cprices = await get_current_prices()
    except Exception:
        cprices = []
    active_coins = _build_active_coins(mycoins, cprices)
    return templates.TemplateResponse('/trade/mypondmain.html', {
        "request": request, "user_No": userno, "user_Name": userName,
        "user_Role": userRole, "setkey": setkey, "license": userLicense,
        "onoffstat": onoffstat[0] if onoffstat else 'N',
        "mysettings": mysettings, "myorders": myorders, "mycoins": active_coins,
        "cprices": cprices,
        "active_version": active_version, "losscut_enabled": losscut_enabled,
        "martin_enabled": martin_enabled
    })


@app.get('/mytradeSet/{userno}')
async def mytradeSet(request: Request, userno: int, db: AsyncSession = Depends(get_db)):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    setkey = request.session.get("setKey")
    trcnt = request.session.get("License")
    serverno = request.session.get("server_No")
    setlist = await selectsetlist(db)
    return templates.TemplateResponse('/trade/setmytrades.html', {
        "request": request, "coinlist": coinlist, "setlist": setlist, "trcnt": trcnt,
        "user_Name": userName, "setkey": setkey, "user_No": userno, "user_Role": userRole, "server_No": serverno
    })


@app.get('/mymtpondSet/{userno}')
async def mypondSet(request: Request, userno: int, db: AsyncSession = Depends(get_db)):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    setkey = request.session.get("setKey")
    trcnt = request.session.get("License")
    serverno = request.session.get("server_No")
    mysetups = await get_mtsetups(userno, db)
    current_setup = mysetups[0] if mysetups else {}
    extra_setup = {"stagnantMinutes": 60, "stagnantMaxBuyCount": 3}
    try:
        extra_raw = await redis_client.get(f"mtpond:extra_setup:{userno}")
        if extra_raw:
            parsed_extra = json.loads(extra_raw)
            if isinstance(parsed_extra, dict):
                extra_setup.update(parsed_extra)
    except Exception:
        pass
    return templates.TemplateResponse('/trade/setmtpond.html', {
        "request": request, "coinlist": coinlist, "trcnt": trcnt,
        "user_Name": userName, "setkey": setkey, "user_No": userno, "user_Role": userRole, "server_No": serverno,
        "current_setup": current_setup, "extra_setup": extra_setup
    })


@app.get('/editSetup')
async def editSetup(
        request: Request,
        setno: str = Query(...),
        coinA: str = Query(...),
        coinB: str = Query(...),
        tabindex: str = Query(...),
        db: AsyncSession = Depends(get_db)
):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    setlist = await selectsetlist(db)
    return templates.TemplateResponse('./trade/editmytrade.html', {
        "request": request, "coinlist": coinlist, "setno": setno,
        "coinA": coinA, "coinB": coinB, "setlist": setlist, "tabindex": tabindex,
        "setkey": request.session.get("setKey"),
        "user_No": request.session.get("user_No"),
        "user_Name": request.session.get("user_Name"),
        "user_Role": request.session.get("user_Role"),
        "server_No": request.session.get("server_No"),
    })


@app.post("/setupbids")
async def setupmybids(
        userno: str = Form(...),
        tabindex: str = Form(...),
        initprice: str = Form(...),
        lcrate: Optional[str] = Form(None),
        lcchk: Optional[str] = Form(None),
        tradeset: str = Form(...),
        coinn1: Optional[str] = Form(None),
        coinn2: Optional[str] = Form(None),
        coinn3: Optional[str] = Form(None),
        setkey: str = Form(...),
        svrno: str = Form(...),
        limityn: Optional[str] = Form(None),
        limitamt: Optional[str] = Form(None),
        db: AsyncSession = Depends(get_db),
):
    uno = int(userno)
    slot = int(tabindex)
    price = initprice.replace(',', '') if initprice else '0'
    tradeset_split = tradeset.split(',')
    tradeset_val = tradeset_split[0]
    bidsetps = tradeset_split[1] if len(tradeset_split) > 1 else "0"
    hno = tradeset_split[1] if len(tradeset_split) > 1 else "0"
    dyn = 'Y' if limityn == 'on' else 'N'
    lmtamt = (limitamt or '').replace(',', '') if limitamt else '0'
    bidrate = 1.0 if lcchk == 'on' else 0.0

    await erasebid(uno, setkey, slot, db)
    for coin in [coinn1, coinn2, coinn3]:
        if coin:
            await setupbid(
                uno, setkey, price, bidsetps, bidrate, lcrate, coin, svrno,
                tradeset_val, hno, dyn, lmtamt, dyn, slot, db
            )
    return RedirectResponse(url=f"/mytradestat/{uno}/{setkey}/{slot}", status_code=303)


@app.post("/setupmtponds")
async def setupmtponds(
        userno: str = Form(...),
        initprice: str = Form(...),
        addprice: str = Form(...),
        limitamt: str = Form(...),
        minmargin: str = Form(...),
        lcrate: Optional[str] = Form(None),
        activeVer: int = Form(..., ge=1, le=12),
        setkey: str = Form(...),
        maxcoincnt: Optional[str] = Form(None),
        totalamt: Optional[str] = Form(None),
        stagnant_minutes: Optional[str] = Form(None),
        stagnant_max_buy_count: Optional[str] = Form(None),
        db: AsyncSession = Depends(get_db),
):
    uno = int(userno)
    try:
        init_amount = int(initprice.replace(',', ''))
        add_amount = int(addprice.replace(',', ''))
        limit_amount = int(limitamt.replace(',', ''))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="투자 금액은 원 단위 정수로 입력해 주세요.") from exc

    try:
        max_coins = int(maxcoincnt) if maxcoincnt else 5
    except ValueError:
        max_coins = 5

    if not 1 <= max_coins <= 30:
        raise HTTPException(status_code=422, detail="최대 매수 코인 수는 1개부터 30개까지 설정할 수 있습니다.")

    if not 10000 <= init_amount <= 100000000:
        raise HTTPException(status_code=422, detail="시작 매수 금액은 10,000원부터 100,000,000원(1억원)까지 설정할 수 있습니다.")
    if not 10000 <= add_amount <= 200000000:
        raise HTTPException(status_code=422, detail="추가 매수 금액은 10,000원부터 200,000,000원(2억원)까지 설정할 수 있습니다.")
    if not 50000 <= limit_amount <= 500000000:
        raise HTTPException(status_code=422, detail="코인당 총 투자 예산은 50,000원부터 500,000,000원(5억원)까지 설정할 수 있습니다.")

    initp = str(init_amount)
    addp = str(add_amount)
    limitp = str(limit_amount)
    lcr = lcrate or '0'
    minm = minmargin.replace(',', '') if minmargin else '0'

    try:
        stagnant_min_val = max(1, min(10080, int(stagnant_minutes))) if stagnant_minutes else 60
    except ValueError:
        stagnant_min_val = 60
    try:
        stagnant_max_cnt_val = max(1, min(50, int(stagnant_max_buy_count))) if stagnant_max_buy_count else 3
    except ValueError:
        stagnant_max_cnt_val = 3
    try:
        await redis_client.set(
            f"mtpond:extra_setup:{uno}",
            json.dumps({
                "stagnantMinutes": stagnant_min_val,
                "stagnantMaxBuyCount": stagnant_max_cnt_val,
            }),
        )
    except Exception:
        pass

    await erasemtpondsetup(uno, setkey, db)
    if not await setupmymtpondset(uno, setkey, initp, addp, limitp, minm, lcr, activeVer, db, maxcoincnt=max_coins):
        raise HTTPException(
            status_code=503,
            detail="mtPond 설정 저장 또는 Redis 설정 동기화에 실패했습니다."
        )
    return RedirectResponse(url=f"/mymtpondstat/{uno}/{setkey}", status_code=303)


@app.post("/setupbid")
async def setupmybid(
        setno: str = Form(...),
        userno: str = Form(...),
        slot: str = Form(...),
        coinn: str = Form(...),
        initprice: str = Form(...),
        lcrate: Optional[str] = Form(None),
        lcchk: Optional[str] = Form(None),
        tradeset: str = Form(...),
        setkey: str = Form(...),
        svrno: str = Form(...),
        limityn: Optional[str] = Form(None),
        limitamt: Optional[str] = Form(None),
        db: AsyncSession = Depends(get_db),
):
    sno = int(setno)
    uno = int(userno)
    slot_num = int(slot)
    price = initprice.replace(',', '') if initprice else '0'
    tradeset_split = tradeset.split(',')
    tradeset_val = tradeset_split[0]
    bidsetps = tradeset_split[1] if len(tradeset_split) > 1 else "0"
    hno = tradeset_split[1] if len(tradeset_split) > 1 else "0"
    dyn = 'Y' if limityn == 'on' else 'N'
    lmtamt = (limitamt or '').replace(',', '') if limitamt else '0'
    bidrate = 1.0 if lcchk == 'on' else 0.0

    await editbidsetup(
        sno, uno, setkey, price, bidsetps, bidrate, lcrate, coinn, int(svrno),
        tradeset_val, hno, dyn, lmtamt, dyn, slot_num, db
    )
    return RedirectResponse(url=f"/mytradestat/{uno}/{setkey}/{slot_num}", status_code=303)


@app.post("/changemypass")
async def change_password(data: dict = Body(...), db: AsyncSession = Depends(get_db)):
    sql = text("UPDATE traceUser SET userPasswd = PASSWORD(:passwd) WHERE userNo = :userno")
    await db.execute(sql, {"passwd": data["passwd"], "userno": data["uno"]})
    await db.commit()
    return {"result": "success"}


@app.post("/updateuserdtl")
async def update_userdetail(
        request: Request,
        uno: str = Form(...),
        apikey1: str = Form(...),
        apikey2: str = Form(...),
        svrno: str = Form(...),
        db: AsyncSession = Depends(get_db),
):
    setkey = request.session.get("setKey")
    await update_userdtl(int(uno), apikey1, apikey2, int(svrno), db)
    return RedirectResponse(url=f"/userEdit/{uno}/{setkey}", status_code=303)


@app.get('/rest_getorder/{userno}/{setkey}/{slot}')
async def restgetorder(userno: int, setkey: str, slot: int, db: AsyncSession = Depends(get_db)):
    orderlist = await get_orderlist(userno, setkey, slot, db)
    return JSONResponse({"success": True, "data": orderlist})


@app.get('/rest_getmtorder/{userno}/{setkey}')
async def restgetmtorder(userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    orderlist = await get_mtorderlist(userno, setkey, db)
    mycoins = await checkwallet(userno, setkey, db)
    try:
        cprices = await get_current_prices()
    except Exception:
        cprices = []
    active_coins = _build_active_coins(mycoins, cprices)
    return JSONResponse({
        "success": True,
        "data": orderlist,
        "coins": active_coins,
        "cprices": cprices,
    })


@app.post('/cancelOrder')
async def cancelorder_api(uno: int = Form(...), setkey: str = Form(...), uuid: str = Form(...),
                          db: AsyncSession = Depends(get_db)):
    order = await cancelorder(uno, setkey, uuid, db)
    return JSONResponse({"success": bool(order), "data": order})


@app.post('/setyns')
async def setyns(setno: int = Form(...), yn: str = Form(...), db: AsyncSession = Depends(get_db)):
    await setonoffs(setno, yn, db)
    return JSONResponse({"success": True, "data": yn})


@app.post('/setautostop')
async def setatstop(sno: int = Form(...), yesno: str = Form(...), db: AsyncSession = Depends(get_db)):
    await setautostop(sno, yesno, db)
    return JSONResponse({"success": True, "data": yesno})


@app.post('/setlosscut')
async def setlosscut(sno: int = Form(...), rate: float = Form(...), onoff: str = Form(...),
                     db: AsyncSession = Depends(get_db)):
    await setlconoff(sno, rate, onoff, db)
    return JSONResponse({"success": True, "data": rate})


@app.get('/upbittop30/{uno}/{setkey}')
async def upbittop30(request: Request, uno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    coins = pyupbit.get_tickers(fiat="KRW")
    return templates.TemplateResponse('/trade/upbittop30.html', {
        "request": request, "trcnt": request.session.get("License"),
        "user_Name": request.session.get("user_Name"), "setkey": setkey,
        "user_No": uno, "user_Role": request.session.get("user_Role"),
        "coins": coins, "server_No": request.session.get("server_No")
    })


# ★ [수정] Redis 캐시 우선 조회 엔드포인트
@app.get('/api/mtpondsetup/{userno}')
async def mtpondsetup_all(userno: int, db: AsyncSession = Depends(get_db)):
    redis_key = f"mtpond:setup:{userno}"
    try:
        cached = await redis_client.get(redis_key)
        if cached:
            return jsonable_encoder([json.loads(cached)])
    except Exception as e:
        print(f"[REDIS][WARN] 캐시 조회 실패: {e}")

    # 캐시 미스 시 DB 조회
    sql = text(
        "SELECT activeYN,initAmt,addAmt,limitAmt,minMargin,maxMargin,tickRate,tickYN,lcRate,lcGap,maxCoincnt, martinYN, stopYN, stopAutoYN, activeVer FROM mtSetup WHERE userNo = :userno AND attrib NOT LIKE :attrib")
    result = await db.execute(sql, {"userno": userno, "attrib": "%XXX%"})
    rows = result.fetchall()
    data = [dict(r._mapping) for r in rows]

    # 캐시에 채워넣기
    if data:
        try:
            await redis_client.set(redis_key, json.dumps(data[0]), ex=3600)
        except Exception:
            pass
    return jsonable_encoder(data)


# ★ [수정] ON/OFF 토글 시 DB 업데이트 및 Redis 즉시 전파
@app.post("/api/mtpondsetonoff/{userno}/{active}")
async def toggle_active_simple(userno: int, active: str, db: AsyncSession = Depends(get_db)):
    active_norm = active.strip().upper()
    if active_norm not in ("Y", "N"):
        raise HTTPException(status_code=400, detail="active 값은 Y 또는 N 이어야 합니다.")
    synced = await setonoff(userno, active_norm, db)
    if synced is None:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    if not synced:
        raise HTTPException(
            status_code=503,
            detail="거래 시작 설정은 저장됐지만 Redis 설정 동기화에 실패했습니다."
        )
    return {"userNo": userno, "activeYN": active_norm, "updated": True}


@app.post("/api/mtpondsetlosscut/{userno}/{active}")
async def toggle_losscut(
        userno: int,
        active: str,
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if userno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")

    active_norm = active.strip().upper()
    if active_norm not in ("Y", "N"):
        raise HTTPException(status_code=400, detail="active 값은 Y 또는 N 이어야 합니다.")

    result = await db.execute(
        text("UPDATE mtSetup SET stopYN = :active WHERE userNo = :userno AND attrib NOT LIKE :attrib"),
        {"active": active_norm, "userno": userno, "attrib": "%XXX%"}
    )
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    await db.commit()
    if not await sync_mtsetup_to_redis(userno, db):
        raise HTTPException(
            status_code=503,
            detail="손절 적용은 저장됐지만 Redis 설정 동기화에 실패했습니다."
        )
    return {"userNo": userno, "stopYN": active_norm, "updated": True}


@app.post("/api/mtpondsetmartin/{userno}/{active}")
async def toggle_martin(
        userno: int,
        active: str,
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if userno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")

    active_norm = active.strip().upper()
    if active_norm not in ("Y", "N"):
        raise HTTPException(status_code=400, detail="active 값은 Y 또는 N 이어야 합니다.")

    result = await db.execute(
        text("UPDATE mtSetup SET martinYN = :active WHERE userNo = :userno AND attrib NOT LIKE :attrib"),
        {"active": active_norm, "userno": userno, "attrib": "%XXX%"}
    )
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
    await db.commit()
    if not await sync_mtsetup_to_redis(userno, db):
        raise HTTPException(
            status_code=503,
            detail="마틴 시스템 설정은 저장됐지만 Redis 설정 동기화에 실패했습니다."
        )
    return {"userNo": userno, "martinYN": active_norm, "updated": True}


@app.post("/api/mtpondsetmaxcoincnt/{userno}/{max_coin_count}")
async def update_max_coin_count(
        userno: int,
        max_coin_count: int,
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if userno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if not (1 <= max_coin_count <= 30):
        raise HTTPException(status_code=400, detail="최대 구매 코인 수는 1개부터 30개까지 설정할 수 있습니다.")

    result = await db.execute(
        text("""
             UPDATE mtSetup
             SET maxCoincnt = :max_coin_count
             WHERE userNo = :userno
               AND attrib NOT LIKE :attrib
               AND activeYN = 'N'
             """),
        {"max_coin_count": max_coin_count, "userno": userno, "attrib": "%XXX%"}
    )
    if result.rowcount == 0:
        active_result = await db.execute(
            text("SELECT activeYN FROM mtSetup WHERE userNo = :userno AND attrib NOT LIKE :attrib LIMIT 1"),
            {"userno": userno, "attrib": "%XXX%"}
        )
        current_setup = active_result.fetchone()
        if current_setup is None:
            raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
        if current_setup[0] == "Y":
            raise HTTPException(status_code=409, detail="거래 중에는 최대 구매 코인 수를 변경할 수 없습니다.")
    await db.commit()
    if not await sync_mtsetup_to_redis(userno, db):
        raise HTTPException(
            status_code=503,
            detail="최대 구매 코인 수는 저장됐지만 Redis 설정 동기화에 실패했습니다."
        )
    return {"userNo": userno, "maxCoincnt": max_coin_count, "updated": True}


@app.post("/api/mtpondsetlcrate/{userno}/{lc_rate}")
async def update_losscut_rate(
        userno: int,
        lc_rate: float,
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if userno != user_session:
        raise HTTPException(status_code=403, detail="권한이 없습니다.")
    if (
        not math.isfinite(lc_rate)
        or not -10 <= lc_rate <= -1
        or not math.isclose(lc_rate * 10, round(lc_rate * 10), rel_tol=0, abs_tol=1e-8)
    ):
        raise HTTPException(status_code=400, detail="손절 설정치는 -10%부터 -1%까지 0.1% 단위여야 합니다.")

    result = await db.execute(
        text("""
             UPDATE mtSetup
             SET lcRate = :lc_rate
             WHERE userNo = :userno
               AND attrib NOT LIKE :attrib
               AND activeYN = 'N'
             """),
        {"lc_rate": lc_rate, "userno": userno, "attrib": "%XXX%"}
    )
    if result.rowcount == 0:
        active_result = await db.execute(
            text("SELECT activeYN FROM mtSetup WHERE userNo = :userno AND attrib NOT LIKE :attrib LIMIT 1"),
            {"userno": userno, "attrib": "%XXX%"}
        )
        current_setup = active_result.fetchone()
        if current_setup is None:
            raise HTTPException(status_code=404, detail="거래 설정을 찾을 수 없습니다.")
        if current_setup[0] == "Y":
            raise HTTPException(status_code=409, detail="거래 중에는 손절 설정치를 변경할 수 없습니다.")
    await db.commit()
    if not await sync_mtsetup_to_redis(userno, db):
        raise HTTPException(
            status_code=503,
            detail="손절 설정치는 저장됐지만 Redis 설정 동기화에 실패했습니다."
        )
    return {"userNo": userno, "lcRate": lc_rate, "updated": True}


@app.post('/api/myorders/{userno}/{setkey}')
async def myorders(userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    try:
        myorders = await api_mtorderlist(userno, db)
        cprices = await get_current_prices()
        return JSONResponse({"success": True, "data": myorders, "cprices": cprices})
    except Exception as e:
        return JSONResponse({"success": False, "data": [], "cprices": []})


@app.post("/api/regLC", status_code=status.HTTP_201_CREATED)
async def register_losscut_log(
        data: LossCutLogRequest,
        db: AsyncSession = Depends(get_db)
):
    sql = text("""
        INSERT INTO losscutLog
            (userNo, coinCode, losscutQty, loscutPrice, currentPrice, lossRate, losscutReason)
        VALUES
            (:userNo, :coinCode, :losscutQty, :loscutPrice, :currentPrice, :lossRate, :losscutReason)
    """)
    try:
        result = await db.execute(sql, data.model_dump())
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    return {"success": True, "logNo": getattr(result, "lastrowid", None)}


@app.get("/api/losscutlogs/{userno}")
async def get_losscut_logs(
        userno: int,
        log_date: date = Query(default_factory=date.today),
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if userno != user_session:
        raise HTTPException(status_code=403, detail="조회 권한이 없습니다.")

    start_at = datetime.combine(log_date, datetime.min.time())
    end_at = start_at + timedelta(days=1)
    result = await db.execute(
        text("""
            SELECT logNo, userNo, coinCode, losscutQty, loscutPrice, currentPrice,
                   lossRate, losscutReason, regDate
            FROM losscutLog
            WHERE userNo = :userno
              AND regDate >= :start_at
              AND regDate < :end_at
            ORDER BY regDate DESC, logNo DESC
        """),
        {
            "userno": userno,
            "start_at": start_at,
            "end_at": end_at,
        }
    )
    return {
        "success": True,
        "date": log_date.isoformat(),
        "items": [dict(row._mapping) for row in result.fetchall()],
    }


@app.get("/phapp/mlogin/{userid}/{passwd}")
async def mlogin(userid: str, passwd: str, db: AsyncSession = Depends(get_db)):
    try:
        query = text(
            "SELECT userNo, userName, setupKey from traceUser where userId = :userid and userPasswd = PASSWORD(:passwd)")
        r = await db.execute(query, {"userid": userid, "passwd": passwd})
        rows = r.fetchone()
        if rows is None:
            return {"error": "No data found for the given data."}
        return {"userno": rows[0], "username": rows[1], "setupkey": rows[2]}
    except Exception as e:
        print("mLogin error:", e)
        return {"error": "Authentication failed"}


@app.get("/api/balance/{userno}/{setkey}")
async def api_my_balance(request: Request, userno: int, setkey: str, db: AsyncSession = Depends(get_db)):
    try:
        mycoins = await checkwallet(userno, setkey, db)
        cprices = await get_current_prices()
        return {"success": True, "userNo": userno, "mycoins": mycoins, "cuprices": cprices}
    except Exception as e:
        print("Get API Balances Error:", e)
        raise HTTPException(status_code=500, detail="지갑 정보를 불러오는데 실패했습니다.")


@app.get("/excoinlist/{userNo}/{setkey}")
async def excoin(request: Request, userNo: int, setkey: str, db: AsyncSession = Depends(get_db)):
    coinlist = pyupbit.get_tickers(fiat="KRW")
    try:
        query = text("SELECT DISTINCT market FROM exCoinlist WHERE userNo in (0, :userno) and attrib NOT LIKE :attrib")
        r = await db.execute(query, {"userno": userNo, "attrib": "%XXX%"})
        rows = r.fetchall()
        excoinlist = [row[0] for row in rows] if rows else []
    except Exception as e:
        print("excoinlist error:", e)
        excoinlist = []
    try:
        excoinlist = sorted(set(excoinlist) | set(await get_upbit_warning_markets()))
    except Exception as e:
        print(f"업비트 거래유의 종목 조회 오류: {e}")
        raise HTTPException(
            status_code=503,
            detail="업비트 거래유의 종목을 불러오는데 실패했습니다.",
        ) from e
    return templates.TemplateResponse('/trade/excoin.html', {
        "request": request, "user_No": userNo, "setkey": setkey,
        "coinlist": coinlist, "excoinlist": excoinlist
    })


# ★ [수정] 제외 코인 변경 시 Redis Set 갱신 및 PubSub 전파
@app.post("/setexCoin/{userNo}")
async def setexcoin(
        request: Request,
        userNo: int,
        selcoin: Optional[List[str]] = Form(default=None, alias="selcoin[]"),
        db: AsyncSession = Depends(get_db)
):
    selcoin = selcoin or []
    try:
        query = text("UPDATE exCoinlist set attrib = :attx WHERE userNo = :userno")
        await db.execute(query, {"attx": "XXXUPXXXUP", "userno": userNo})
        for coin in selcoin:
            query = text("INSERT INTO exCoinlist (userNo, market) values (:userNo, :market)")
            await db.execute(query, {"userNo": userNo, "market": coin})
        await db.commit()

        # ★ DB 갱신 후 Redis Set 업데이트 및 알림
        await sync_excoins_to_redis(userNo, db)
    except Exception as e:
        await db.rollback()
        print("setexcoin error:", e)
    return RedirectResponse(url=f"/excoinlist/{userNo}/{request.session.get('setKey')}", status_code=303)


@app.get("/balancegraph/{uno}")
async def balance_graph(
        request: Request,
        uno: int,
        user_session: int = Depends(require_login),
        db: AsyncSession = Depends(get_db)
):
    if uno != user_session:
        return RedirectResponse(url="/", status_code=303)

    userName = request.session.get("user_Name")
    userRole = request.session.get("user_Role")
    setKey = request.session.get("setKey")

    sql = text("""
               SELECT logNo, timeStamp, totalKRW, balanceKRW
               FROM walletBalance
               WHERE userNo = :userno AND attrib NOT LIKE :xattr
               ORDER BY timeStamp DESC
                   LIMIT 240
               """)
    result = await db.execute(sql, {"userno": uno, "xattr": "%XXX%"})
    rows = result.fetchall()

    items = []
    tval = []
    ival = []

    for r in rows:
        ts_str = r[1].strftime("%Y-%m-%d %H:%M") if isinstance(r[1], datetime) else str(r[1])
        total_krw = int(r[2]) if r[2] is not None else 0
        items.append([r[0], ts_str, total_krw])
        tval.append(ts_str)
        ival.append(total_krw)

    return templates.TemplateResponse(
        "/trade/incsum.html",
        {
            "request": request,
            "user_No": uno,
            "user_Name": userName,
            "user_Role": userRole,
            "setkey": setKey,
            "items": items,
            "tval": json.dumps(tval),
            "ival": json.dumps(ival),
        }
    )


# ==========================================
# 자산 추이 그래프 데이터 조회 API
# ==========================================
@app.get("/api/balancegraph/{uno}")
async def api_balance_graph(
    uno: int,
    limit: int = Query(120, ge=1, le=500),
    db: AsyncSession = Depends(get_db)
):
    """
    지갑 자산 추이 그래프용 JSON API (공개 접근 허용)
    """
    try:
        sql = text("""
            SELECT logNo, timeStamp, totalKRW, balanceKRW
            FROM walletBalance
            WHERE userNo = :userno AND attrib NOT LIKE :xattr
            ORDER BY timeStamp ASC
            LIMIT :limit
        """)
        result = await db.execute(sql, {"userno": uno, "xattr": "%XXX%", "limit": limit})
        rows = result.fetchall()

        items = []
        labels = []
        total_krw_list = []
        balance_krw_list = []

        for r in rows:
            ts_str = r[1].strftime("%Y-%m-%d %H:%M") if isinstance(r[1], datetime) else str(r[1])
            tot_krw = int(r[2]) if r[2] is not None else 0
            bal_krw = int(r[3]) if r[3] is not None else 0

            items.append({
                "logNo": r[0],
                "timeStamp": ts_str,
                "totalKRW": tot_krw,
                "balanceKRW": bal_krw
            })
            labels.append(ts_str)
            total_krw_list.append(tot_krw)
            balance_krw_list.append(bal_krw)

        return JSONResponse({
            "success": True,
            "userNo": uno,
            "count": len(items),
            "data": {
                "items": items,
                "chart": {
                    "labels": labels,
                    "totalKRW": total_krw_list,
                    "balanceKRW": balance_krw_list
                }
            }
        })

    except Exception as e:
        print(f"[API ERROR] balancegraph 조회 실패 (uno: {uno}):", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="데이터 조회 중 오류가 발생했습니다."
        )


# ==========================================
# 관리자(djkim) 전용: 전체 사용자 자산상태 및 변동내역 모니터링
# ==========================================
def is_djkim_admin(request: Request) -> bool:
    user_id = str(request.session.get("user_Id") or "").strip().lower()
    user_name = str(request.session.get("user_Name") or "").strip().lower()
    return user_id == "djkim" or user_name == "djkim"


async def _fetch_single_user_live_wallet(
    user_no: int,
    key1: Optional[str],
    key2: Optional[str],
    cprices: list,
    price_map: dict,
) -> dict:
    if not key1 or not key2:
        return {
            "userNo": user_no,
            "live_ok": False,
            "apiKeyStatus": "NO_KEY",
            "apiKeyError": "API 키 미등록",
            "krw_balance": None,
            "coin_eval_krw": None,
            "total_krw": None,
            "coins": [],
        }
    try:
        upbit = pyupbit.Upbit(key1.strip(), key2.strip())
        headers = upbit._request_headers()
        async with httpx.AsyncClient(timeout=8.0) as client:
            res = await client.get("https://api.upbit.com/v1/accounts", headers=headers)
            data = res.json()

        if res.status_code != 200 or not isinstance(data, list):
            err_info = data.get("error", {}) if isinstance(data, dict) else {}
            err_name = str(err_info.get("name") or "").strip().lower()
            err_msg = str(err_info.get("message") or f"HTTP {res.status_code}").strip()

            if err_name == "expired_access_key" or "expired" in err_msg.lower():
                key_status = "EXPIRED"
            elif err_name in ("invalid_access_key", "jwt_verification", "no_authorization_ip", "out_of_scope") or res.status_code == 401:
                key_status = "INVALID"
            else:
                key_status = "ERROR"

            return {
                "userNo": user_no,
                "live_ok": False,
                "apiKeyStatus": key_status,
                "apiKeyError": f"{err_name}: {err_msg}" if err_name else err_msg,
                "krw_balance": None,
                "coin_eval_krw": None,
                "total_krw": None,
                "coins": [],
            }

        balances = data
        krw_balance = 0.0
        for item in balances:
            if item.get("currency") == "KRW":
                krw_balance = float(item.get("balance") or 0) + float(item.get("locked") or 0)
                break

        active_coins = _build_active_coins(balances, cprices)
        coin_eval_krw = sum(c["eval_amt"] for c in active_coins)
        total_krw = krw_balance + coin_eval_krw
        return {
            "userNo": user_no,
            "live_ok": True,
            "apiKeyStatus": "VALID",
            "apiKeyError": "",
            "krw_balance": round(krw_balance),
            "coin_eval_krw": round(coin_eval_krw),
            "total_krw": round(total_krw),
            "coins": active_coins,
        }
    except Exception as e:
        print(f"[ADMIN-ASSETS][WARN] userNo={user_no} 실시간 잔고 조회 실패: {e}")
        return {
            "userNo": user_no,
            "live_ok": False,
            "apiKeyStatus": "ERROR",
            "apiKeyError": str(e),
            "krw_balance": None,
            "coin_eval_krw": None,
            "total_krw": None,
            "coins": [],
        }


async def _fetch_all_users_assets(db: AsyncSession) -> dict:
    # 1. 전체 사용자 조회
    user_sql = text("""
        SELECT userNo, userId, userName, serverNo, userRole, apiKey1, apiKey2, lastLogin
        FROM traceUser
        WHERE attrib NOT LIKE :xattr
        ORDER BY userNo ASC
    """)
    user_res = await db.execute(user_sql, {"xattr": "%XXX%"})
    users = user_res.fetchall()

    # 2. mtSetup 조회 (봇 ON/OFF, 버전 등)
    setup_sql = text("""
        SELECT userNo, activeYN, activeVer, initAmt, addAmt, limitAmt, maxCoincnt
        FROM mtSetup
        WHERE attrib NOT LIKE :xattr
    """)
    setup_res = await db.execute(setup_sql, {"xattr": "%XXX%"})
    setup_map = {}
    for s in setup_res.fetchall():
        setup_map[s[0]] = {
            "activeYN": s[1] or "N",
            "activeVer": s[2],
            "initAmt": int(s[3] or 0),
            "addAmt": int(s[4] or 0),
            "limitAmt": int(s[5] or 0),
            "maxCoincnt": int(s[6] or 0),
        }

    # 3. walletBalance 최근 내역 조회 (최신 2000건 기준 사용자별 그룹핑)
    bal_sql = text("""
        SELECT userNo, timeStamp, totalKRW, balanceKRW
        FROM walletBalance
        WHERE attrib NOT LIKE :xattr
        ORDER BY timeStamp DESC
        LIMIT 2000
    """)
    bal_res = await db.execute(bal_sql, {"xattr": "%XXX%"})
    history_map: Dict[int, list] = {}
    for r in bal_res.fetchall():
        uno = r[0]
        ts = r[1]
        ts_str = ts.strftime("%Y-%m-%d %H:%M") if isinstance(ts, datetime) else str(ts)
        entry = {
            "timeStamp": ts_str,
            "dt": ts if isinstance(ts, datetime) else None,
            "totalKRW": int(r[2]) if r[2] is not None else 0,
            "balanceKRW": int(r[3]) if r[3] is not None else 0,
        }
        history_map.setdefault(uno, []).append(entry)

    # 4. 현재가 1회 조회 + 실시간 잔고 병렬 조회
    try:
        cprices = await get_current_prices()
    except Exception:
        cprices = []
    price_map = {p["market"]: float(p["trade_price"]) for p in (cprices or []) if p.get("market") and p.get("trade_price")}

    live_results = await asyncio.gather(*(
        _fetch_single_user_live_wallet(u[0], u[5], u[6], cprices, price_map)
        for u in users
    ))
    live_map = {item["userNo"]: item for item in live_results}

    # 5. 사용자별 통합 데이터 조립
    now_dt = datetime.now()
    user_cards = []
    sum_total_krw = 0
    sum_krw_balance = 0
    sum_day_diff = 0
    active_bot_count = 0
    expired_key_count = 0

    for u in users:
        uno, uid, uname, svr_no, urole, k1, k2, last_login = u
        setup_info = setup_map.get(uno, {"activeYN": "N", "activeVer": None, "initAmt": 0, "addAmt": 0, "limitAmt": 0, "maxCoincnt": 0})
        if setup_info["activeYN"] == "Y":
            active_bot_count += 1

        live = live_map.get(uno, {})
        hist_desc = history_map.get(uno, [])
        hist_asc = list(reversed(hist_desc[:60]))

        latest_db_total = hist_desc[0]["totalKRW"] if hist_desc else 0
        latest_db_krw = hist_desc[0]["balanceKRW"] if hist_desc else 0

        total_krw = live["total_krw"] if live.get("live_ok") and live.get("total_krw") is not None else latest_db_total
        krw_balance = live["krw_balance"] if live.get("live_ok") and live.get("krw_balance") is not None else latest_db_krw
        coin_eval_krw = live["coin_eval_krw"] if live.get("live_ok") and live.get("coin_eval_krw") is not None else max(0, total_krw - krw_balance)

        # 직전 기록 대비 변동 (실시간 값이 있으면 최신 DB 기록 또는 직전 기록과 비교)
        prev_base = hist_desc[1]["totalKRW"] if len(hist_desc) >= 2 else (hist_desc[0]["totalKRW"] if hist_desc else total_krw)
        if live.get("live_ok") and hist_desc:
            prev_base = hist_desc[0]["totalKRW"]
        prev_diff = total_krw - prev_base
        prev_diff_pct = round((prev_diff / prev_base * 100.0), 2) if prev_base > 0 else 0.0

        # 24시간 전(또는 가장 가까운 과거) 대비 변동
        day_base = None
        for h in hist_desc:
            if h["dt"] and (now_dt - h["dt"]).total_seconds() >= 20 * 3600:
                day_base = h["totalKRW"]
                break
        if day_base is None and len(hist_desc) >= 8:
            day_base = hist_desc[7]["totalKRW"]
        elif day_base is None and hist_desc:
            day_base = hist_desc[-1]["totalKRW"]

        day_diff = (total_krw - day_base) if day_base is not None else 0
        day_diff_pct = round((day_diff / day_base * 100.0), 2) if day_base and day_base > 0 else 0.0

        sum_total_krw += total_krw
        sum_krw_balance += krw_balance
        sum_day_diff += day_diff

        last_login_str = last_login.strftime("%Y-%m-%d %H:%M") if isinstance(last_login, datetime) else (str(last_login) if last_login else "-")
        api_key_status = live.get("apiKeyStatus") or ("NO_KEY" if not (k1 and k2) else "ERROR")
        api_key_error = live.get("apiKeyError") or ""
        if api_key_status == "EXPIRED":
            expired_key_count += 1

        user_cards.append({
            "userNo": uno,
            "userId": uid,
            "userName": uname,
            "serverNo": svr_no,
            "userRole": urole,
            "hasApiKey": bool(k1 and k2),
            "liveOk": bool(live.get("live_ok")),
            "apiKeyStatus": api_key_status,
            "apiKeyError": api_key_error,
            "lastLogin": last_login_str,
            "activeYN": setup_info["activeYN"],
            "activeVer": setup_info["activeVer"],
            "maxCoincnt": setup_info["maxCoincnt"],
            "limitAmt": setup_info["limitAmt"],
            "totalKRW": total_krw,
            "balanceKRW": krw_balance,
            "coinEvalKRW": coin_eval_krw,
            "coinCount": len(live.get("coins") or []),
            "coins": live.get("coins") or [],
            "prevDiff": prev_diff,
            "prevDiffPct": prev_diff_pct,
            "dayDiff": day_diff,
            "dayDiffPct": day_diff_pct,
            "history": [{"timeStamp": h["timeStamp"], "totalKRW": h["totalKRW"], "balanceKRW": h["balanceKRW"]} for h in hist_asc],
        })

    return {
        "updatedAt": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "totalUsers": len(user_cards),
            "activeBots": active_bot_count,
            "expiredKeyCount": expired_key_count,
            "sumTotalKRW": sum_total_krw,
            "sumBalanceKRW": sum_krw_balance,
            "sumCoinEvalKRW": max(0, sum_total_krw - sum_krw_balance),
            "sumDayDiff": sum_day_diff,
        },
        "users": user_cards,
    }


@app.get("/admin/users-assets")
async def admin_users_assets_page(
    request: Request,
    user_session: int = Depends(require_login),
    db: AsyncSession = Depends(get_db),
):
    if not is_djkim_admin(request):
        return RedirectResponse(url="/market-home", status_code=303)

    overview = await _fetch_all_users_assets(db)
    return templates.TemplateResponse(
        "/wallet/admin_users_assets.html",
        {
            "request": request,
            "user_No": user_session,
            "user_Name": request.session.get("user_Name"),
            "user_Role": request.session.get("user_Role"),
            "setkey": request.session.get("setKey"),
            "overview": overview,
        },
    )


@app.get("/api/admin/users-assets")
async def api_admin_users_assets(
    request: Request,
    user_session: int = Depends(require_login),
    db: AsyncSession = Depends(get_db),
):
    if not is_djkim_admin(request):
        raise HTTPException(status_code=403, detail="djkim 관리자만 접근할 수 있습니다.")
    overview = await _fetch_all_users_assets(db)
    return JSONResponse({"success": True, **overview})


@app.get("/api/admin/user-assets/{target_uno}")
async def api_admin_single_user_assets(
    target_uno: int,
    request: Request,
    limit: int = Query(120, ge=1, le=500),
    user_session: int = Depends(require_login),
    db: AsyncSession = Depends(get_db),
):
    if not is_djkim_admin(request):
        raise HTTPException(status_code=403, detail="djkim 관리자만 접근할 수 있습니다.")

    u_sql = text("SELECT userNo, userId, userName, apiKey1, apiKey2 FROM traceUser WHERE userNo = :uno AND attrib NOT LIKE :xattr LIMIT 1")
    u_row = (await db.execute(u_sql, {"uno": target_uno, "xattr": "%XXX%"})).fetchone()
    if not u_row:
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")

    try:
        cprices = await get_current_prices()
    except Exception:
        cprices = []
    price_map = {p["market"]: float(p["trade_price"]) for p in (cprices or []) if p.get("market") and p.get("trade_price")}
    live = await _fetch_single_user_live_wallet(u_row[0], u_row[3], u_row[4], cprices, price_map)

    hist_sql = text("""
        SELECT timeStamp, totalKRW, balanceKRW
        FROM walletBalance
        WHERE userNo = :uno AND attrib NOT LIKE :xattr
        ORDER BY timeStamp DESC
        LIMIT :limit
    """)
    hist_rows = (await db.execute(hist_sql, {"uno": target_uno, "xattr": "%XXX%", "limit": limit})).fetchall()
    history_desc = [
        {
            "timeStamp": r[0].strftime("%Y-%m-%d %H:%M") if isinstance(r[0], datetime) else str(r[0]),
            "totalKRW": int(r[1]) if r[1] is not None else 0,
            "balanceKRW": int(r[2]) if r[2] is not None else 0,
        }
        for r in hist_rows
    ]

    return JSONResponse({
        "success": True,
        "userNo": u_row[0],
        "userId": u_row[1],
        "userName": u_row[2],
        "live": live,
        "history": list(reversed(history_desc)),
    })