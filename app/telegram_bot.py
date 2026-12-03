"""Telegram bot for Healthcare Price Intelligence.

    export TELEGRAM_BOT_TOKEN="123456:ABC..."
    export API_BASE_URL="http://localhost:8000"       # optional
    export MINIAPP_URL="https://your-domain/miniapp"  # optional, enables the Mini App button
    python app/telegram_bot.py

Commands
--------
``/start``   introduction and the Mini App button
``/price``   guided price estimate (conversational)
``/check``   guided price check against a quoted amount
``/regions`` list the regions present in the data
``/about``   model performance and limitations

Design notes
------------
The bot calls the same FastAPI service the Mini App uses, so there is exactly
one inference implementation. It is *not* an LLM chatbot: it is a thin,
deterministic front-end onto the price model, which is where the substance
lives.

Every anomaly reply repeats the statistical-unusualness caveat. That is
deliberate: a short chat message is exactly the context in which a user is most
likely to read "unusual" as "you are being overcharged".
"""

from __future__ import annotations

import html
import logging
import os

import httpx
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
    Update,
    WebAppInfo,
)
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("bot")

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
MINIAPP_URL = os.environ.get("MINIAPP_URL", "")
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")

SERVICE, REGION, PRICE = range(3)

ASSESSMENT_EMOJI = {
    "typical": "🟢",
    "somewhat_unusual": "🟡",
    "unusual": "🟠",
    "highly_unusual": "🔴",
}

DISCLAIMER = (
    "<i>This describes published price lists. An unusual price is a statistical "
    "observation, not evidence of overcharging — equipment, specialist experience "
    "and what is bundled into a price are not in the data.</i>"
)


def uzs(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:,.0f}".replace(",", " ") + " UZS"


async def api_post(path: str, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=25) as client:
        r = await client.post(f"{API_BASE}{path}", json=payload)
        r.raise_for_status()
        return r.json()


async def api_get(path: str, params: dict | None = None) -> dict:
    async with httpx.AsyncClient(timeout=25) as client:
        r = await client.get(f"{API_BASE}{path}", params=params or {})
        r.raise_for_status()
        return r.json()


def main_keyboard() -> InlineKeyboardMarkup | None:
    if not MINIAPP_URL:
        return None
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("📊 Open Price Explorer",
                             web_app=WebAppInfo(url=MINIAPP_URL))
    ]])


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


async def start(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        meta = await api_get("/meta")
        rows = f"{meta.get('rows', 0):,}".replace(",", " ")
        clinics = meta.get("n_clinics", 0)
        stats = f"Built on {rows} published prices from {clinics} clinics.\n\n"
    except Exception:
        stats = ""

    await update.message.reply_text(
        "<b>Healthcare Price Intelligence</b>\n\n"
        f"{stats}"
        "I estimate what a healthcare service typically costs, and tell you whether "
        "a quoted price is statistically unusual.\n\n"
        "<b>/price</b> — estimate a service price\n"
        "<b>/check</b> — check a quoted price\n"
        "<b>/regions</b> — available regions\n"
        "<b>/about</b> — model details and limitations\n\n"
        + DISCLAIMER,
        parse_mode=ParseMode.HTML,
        reply_markup=main_keyboard(),
    )


async def about(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        meta = await api_get("/meta")
    except Exception:
        await update.message.reply_text("The service is unavailable right now.")
        return
    m = meta.get("model", {})
    mae = m.get("test_mae")
    med = m.get("test_median_ae")
    await update.message.reply_text(
        "<b>Model</b>\n"
        f"Algorithm: <code>{html.escape(str(m.get('name')))}</code>\n"
        f"Target: <code>{html.escape(str(m.get('target')))}</code>\n"
        f"Mean absolute error: {uzs(mae)}\n"
        f"Median absolute error: {uzs(med)}\n"
        f"Interval coverage: {m.get('interval_empirical', 0):.0f}% "
        f"(target {float(m.get('interval_nominal') or 0) * 100:.0f}%)\n\n"
        "<b>Limitations</b>\n"
        "• Listed prices, not amounts actually paid\n"
        "• Coverage concentrated in Tashkent\n"
        "• Most services appear only once in the data\n"
        "• Equipment, seniority and bundling are unobserved\n\n"
        + DISCLAIMER,
        parse_mode=ParseMode.HTML,
    )


async def regions_cmd(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    meta = await api_get("/meta")
    lines = "\n".join(f"• {html.escape(r)}" for r in meta["regions"])
    await update.message.reply_text(f"<b>Regions</b>\n{lines}",
                                    parse_mode=ParseMode.HTML)


# --------------------------------------------------------------------------- #
# /price conversation
# --------------------------------------------------------------------------- #


async def price_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data.clear()
    ctx.user_data["mode"] = "price"
    await update.message.reply_text(
        "Which service? (e.g. <i>УЗИ щитовидной железы</i>, <i>МРТ головного мозга</i>)\n"
        "Send /cancel to stop.",
        parse_mode=ParseMode.HTML, reply_markup=ReplyKeyboardRemove())
    return SERVICE


async def check_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data.clear()
    ctx.user_data["mode"] = "check"
    await update.message.reply_text(
        "Which service do you want to check?\nSend /cancel to stop.",
        reply_markup=ReplyKeyboardRemove())
    return SERVICE


async def got_service(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data["service"] = update.message.text.strip()
    try:
        meta = await api_get("/meta")
        regions = meta["regions"]
    except Exception:
        regions = ["г. Ташкент"]
    kb = ReplyKeyboardMarkup([[r] for r in regions], one_time_keyboard=True,
                             resize_keyboard=True)
    await update.message.reply_text("Which region?", reply_markup=kb)
    return REGION


async def got_region(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data["region"] = update.message.text.strip()
    if ctx.user_data.get("mode") == "check":
        await update.message.reply_text(
            "What price were you quoted, in UZS? (digits only)",
            reply_markup=ReplyKeyboardRemove())
        return PRICE
    await send_estimate(update, ctx)
    return ConversationHandler.END


async def got_price(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    raw = update.message.text.replace(" ", "").replace(",", "").replace(".", "")
    if not raw.isdigit() or int(raw) <= 0:
        await update.message.reply_text("Please send a positive number, e.g. 950000")
        return PRICE
    ctx.user_data["actual_price"] = float(raw)
    await send_check(update, ctx)
    return ConversationHandler.END


async def send_estimate(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    d = ctx.user_data
    try:
        est = await api_post("/estimate",
                             {"service": d["service"], "region": d["region"]})
    except Exception as exc:
        log.exception("estimate failed")
        await update.message.reply_text(f"Could not get an estimate: {exc}")
        return

    conf_note = ""
    if est["confidence"] in ("low", "very_low"):
        conf_note = ("\n⚠️ <i>Only "
                     f"{est['comparable_observations']} comparable listing(s) — "
                     "treat this as indicative only.</i>")

    await update.message.reply_text(
        f"<b>{html.escape(est['service_query'])}</b>\n"
        f"{html.escape(est['region'])}\n\n"
        f"💰 <b>Expected: {uzs(est['expected_price'])}</b>\n"
        f"📊 {int(est['interval_level'] * 100)}% range: "
        f"{uzs(est['range_low'])} – {uzs(est['range_high'])}\n"
        f"📈 Market median: {uzs(est['market_median'])}\n"
        f"🔍 Comparable listings: {est['comparable_observations']}"
        f"{conf_note}\n\n" + DISCLAIMER,
        parse_mode=ParseMode.HTML, reply_markup=main_keyboard())


async def send_check(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    d = ctx.user_data
    try:
        res = await api_post("/check", {
            "service": d["service"], "region": d["region"],
            "actual_price": d["actual_price"]})
    except Exception as exc:
        log.exception("check failed")
        await update.message.reply_text(f"Could not check that price: {exc}")
        return

    est = res["estimate"]
    emoji = ASSESSMENT_EMOJI.get(res["assessment"], "⚪")
    label = res["assessment"].replace("_", " ").upper()
    sign = "+" if res["pct_deviation"] >= 0 else ""

    await update.message.reply_text(
        f"<b>{html.escape(est['service_query'])}</b>\n"
        f"{html.escape(est['region'])}\n\n"
        f"Quoted:   <b>{uzs(res['actual_price'])}</b>\n"
        f"Expected: {uzs(est['expected_price'])}\n"
        f"Range:    {uzs(est['range_low'])} – {uzs(est['range_high'])}\n\n"
        f"Difference: <b>{sign}{res['pct_deviation']:.0f}%</b>\n"
        f"Anomaly score: {res['anomaly_score']:+.2f}σ\n\n"
        f"{emoji} <b>{label}</b>\n"
        f"{html.escape(res['interpretation'])}\n\n" + DISCLAIMER,
        parse_mode=ParseMode.HTML, reply_markup=main_keyboard())


async def cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data.clear()
    await update.message.reply_text("Cancelled.", reply_markup=ReplyKeyboardRemove())
    return ConversationHandler.END


def build_application() -> Application:
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")
    app = Application.builder().token(TOKEN).build()

    conv = ConversationHandler(
        entry_points=[CommandHandler("price", price_start),
                      CommandHandler("check", check_start)],
        states={
            SERVICE: [MessageHandler(filters.TEXT & ~filters.COMMAND, got_service)],
            REGION: [MessageHandler(filters.TEXT & ~filters.COMMAND, got_region)],
            PRICE: [MessageHandler(filters.TEXT & ~filters.COMMAND, got_price)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("about", about))
    app.add_handler(CommandHandler("regions", regions_cmd))
    app.add_handler(conv)
    return app


if __name__ == "__main__":
    log.info("starting bot against API %s", API_BASE)
    build_application().run_polling(allowed_updates=Update.ALL_TYPES)
