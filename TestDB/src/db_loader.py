
import mysql.connector
from src.configg import MYSQL_CONFIG

def save_to_db(df):

    conn = mysql.connector.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    sql = """
    INSERT INTO listings(title, price)
    VALUES(%s,%s)
    ON DUPLICATE KEY UPDATE price=VALUES(price)
    """

    for _, row in df.iterrows():
        cursor.execute(sql, (row["title"], row["price"]))

    conn.commit()
    conn.close()
