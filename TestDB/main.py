import asyncio
from src.crawler_async import crawl_many
from src.html_parser import parse_listings
from src.cleaner import clean_data
from src.db_loader import save_to_db
from src.configg import BASE_URL

async def run():

    urls = [f"{BASE_URL}/p{i}" for i in range(1,5)]

    html_pages = await crawl_many(urls)

    all_data = []

    for html in html_pages:
        raw = parse_listings(html)
        all_data.extend(raw)

    df = clean_data(all_data)

    save_to_db(df)

asyncio.run(run())
