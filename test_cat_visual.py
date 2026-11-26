"""Визуальная проверка рескина в кота.

Грузит игру с CAT_RESKIN_JS, стартует, ждёт пока кот побежит, делает
скриншот canvas. Сохраняет в /tmp/cat_check.png для визуального контроля.
"""
import asyncio
import os
import sys

from playwright.async_api import async_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dino_neat import CAT_RESKIN_JS, GAME_URL  # noqa: E402

OUT = "/tmp/cat_check.png"


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(
            headless=True, args=["--disable-gpu", "--no-sandbox"])
        page = await b.new_page(viewport={"width": 800, "height": 600})
        await page.add_init_script(CAT_RESKIN_JS)
        await page.goto(GAME_URL, wait_until="domcontentloaded")
        await asyncio.sleep(1.5)        # пусть Runner инициализируется, патч наложится
        await page.keyboard.press("Space")   # старт
        await asyncio.sleep(2.2)        # кот бежит, виляет хвостом
        loc = page.locator(".runner-canvas").first
        await loc.screenshot(path=OUT)
        print("saved", OUT, os.path.getsize(OUT), "bytes")
        await b.close()


if __name__ == "__main__":
    asyncio.run(main())
