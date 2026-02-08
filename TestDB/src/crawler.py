from selenium import webdriver
import time

def get_html(url):

    driver = webdriver.Chrome()

    driver.get(url)
    time.sleep(5)

    html = driver.page_source

    driver.quit()

    return html
