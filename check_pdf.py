import requests

for aid in ["2103.00020", "2006.03622"]:
    url = f"https://arxiv.org/pdfs/{aid}.pdf"
    try:
        r = requests.get(url, stream=True, timeout=30)
        print(aid, "HTTP", r.status_code, "Content-length:", r.headers.get("content-length"))
        r.close()
    except Exception as e:
        print(aid, "ERROR:", e)
