import asyncio
from playwright.async_api import async_playwright
from src.stealth import apply_stealth

async def crawl_page(browser, url):

    page = await browser.new_page()

    await apply_stealth(page)

    await page.goto(url)

    await page.wait_for_timeout(3000)

    html = await page.content()

    await page.close()

    return html


async def crawl_many(urls):

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"]
        )

        tasks = [crawl_page(browser, url) for url in urls]

        results = await asyncio.gather(*tasks)

        await browser.close()

        return results
