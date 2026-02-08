import random

async def apply_stealth(page):

    await page.set_extra_http_headers({
        "User-Agent": "Mozilla/5.0 Chrome/120"
    })

    await page.wait_for_timeout(random.randint(1000,3000))
