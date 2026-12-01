import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf

# Daftar emiten IHSG (wajib akhiran .JK untuk Yahoo Finance)
WATCHLIST = [
    "BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "BRIS.JK",
    "TLKM.JK", "ASII.JK", "UNTR.JK", "ADRO.JK", "PTBA.JK",
    "ANTM.JK", "INCO.JK", "MDKA.JK", "AMMN.JK", "PGAS.JK",
    "ICBP.JK", "KLBF.JK", "CPIN.JK", "SMGR.JK", "GOTO.JK",
]

# Parameter filter volume
MIN_VOL_RATIO = 1.2     # Minimal 1.2x rata-rata volume 20 hari
SPIKE_VOL_RATIO = 1.5   # Penanda lonjakan volume kuat


def hitung_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi.fillna(50.0)


def analisa_saham(ticker: str):
    try:
        df = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=True)
        if df is None or df.empty:
            return None

        df = df.dropna(subset=["Open", "Close", "Volume"])
        if len(df) < 60:
            return None

        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()
        df["VOL_MA20"] = df["Volume"].rolling(20).mean()
        df["RSI14"] = hitung_rsi(df["Close"], 14)

        last = df.iloc[-1]
        prev = df.iloc[-2]

        if pd.isna(last["VOL_MA20"]) or last["VOL_MA20"] == 0 or prev["Close"] == 0:
            return None

        close = float(last["Close"])
        open_price = float(last["Open"])
        ma20 = float(last["MA20"])
        ma50 = float(last["MA50"])
        ma200 = float(last["MA200"]) if not pd.isna(last["MA200"]) else None
        rsi = float(last["RSI14"])
        vol_ratio = float(last["Volume"] / last["VOL_MA20"])
        pct_change = ((close - float(prev["Close"])) / float(prev["Close"])) * 100

        status = None
        if close > ma20 and close > ma50 and close >= open_price and vol_ratio >= MIN_VOL_RATIO:
            status = "BULLISH"
        elif close < ma20 and close < ma50 and close < open_price and vol_ratio >= MIN_VOL_RATIO:
            status = "BEARISH"

        if not status:
            return None

        if ma200 is None:
            ma200_label = "MA200 N/A"
        elif close > ma200:
            ma200_label = "Di atas MA200"
        else:
            ma200_label = "Di bawah MA200"

        return {
            "kode": ticker.replace(".JK", ""),
            "status": status,
            "close": close,
            "pct": pct_change,
            "vol_ratio": vol_ratio,
            "spike": vol_ratio >= SPIKE_VOL_RATIO,
            "rsi": rsi,
            "ma200_label": ma200_label,
        }

    except Exception as err:
        print(f"[ERROR] Gagal memproses {ticker}: {err}")
        return None


def split_pesan(text: str, max_len: int = 3900):
    chunks, current = [], ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > max_len:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)
    return chunks


def kirim_telegram(pesan: str):
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        raise ValueError("TELEGRAM_TOKEN atau TELEGRAM_CHAT_ID belum diatur di GitHub Secrets.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for bagian in split_pesan(pesan):
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": bagian,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"[TELEGRAM ERROR] {resp.status_code}: {resp.text}")
            resp.raise_for_status()


def format_laporan(bullish_list, bearish_list) -> str:
    now_wib = datetime.now(pytz.timezone("Asia/Jakarta")).strftime("%d-%m-%Y %H:%M WIB")
    now_wit = datetime.now(pytz.timezone("Asia/Jayapura")).strftime("%H:%M WIT")

    lines = [
        "<b>HASIL SCAN SAHAM IHSG</b>",
        f"Waktu: {now_wib} ({now_wit})",
        f"Total dipindai: {len(WATCHLIST)} emiten\n",
    ]

    if bullish_list:
        lines.append("<b>SINYAL BULLISH</b>")
        for item in bullish_list:
            tag = " [VOL SPIKE]" if item["spike"] else ""
            lines.append(
                f"• <b>{item['kode']}</b>{tag} | Rp{item['close']:,.0f} ({item['pct']:+.2f}%)\n"
                f"  Vol: {item['vol_ratio']:.2f}x | RSI: {item['rsi']:.1f} | {item['ma200_label']}"
            )
        lines.append("")

    if bearish_list:
        lines.append("<b>SINYAL BEARISH</b>")
        for item in bearish_list:
            tag = " [VOL SPIKE]" if item["spike"] else ""
            lines.append(
                f"• <b>{item['kode']}</b>{tag} | Rp{item['close']:,.0f} ({item['pct']:+.2f}%)\n"
                f"  Vol: {item['vol_ratio']:.2f}x | RSI: {item['rsi']:.1f} | {item['ma200_label']}"
            )
        lines.append("")

    if not bullish_list and not bearish_list:
        lines.append("Belum ada emiten yang memenuhi kriteria MA20/50 dan lonjakan volume saat ini.")

    return "\n".join(lines)


def main():
    bullish_list = []
    bearish_list = []

    print(f"Memulai scan {len(WATCHLIST)} saham...")
    for ticker in WATCHLIST:
        hasil = analisa_saham(ticker)
        if hasil:
            print(f"Terdeteksi {hasil['status']}: {hasil['kode']} (Vol {hasil['vol_ratio']:.2f}x)")
            if hasil["status"] == "BULLISH":
                bullish_list.append(hasil)
            else:
                bearish_list.append(hasil)
        time.sleep(0.3)

    bullish_list.sort(key=lambda x: x["vol_ratio"], reverse=True)
    bearish_list.sort(key=lambda x: x["vol_ratio"], reverse=True)

    laporan = format_laporan(bullish_list, bearish_list)
    kirim_telegram(laporan)
    print("Laporan berhasil dikirim ke Telegram.")


if __name__ == "__main__":
    main()
