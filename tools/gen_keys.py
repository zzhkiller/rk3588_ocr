import requests

URL = "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/ppocr_keys_v1.txt"

def download_keys(save_path="models/keys.txt"):
    r = requests.get(URL)
    lines = r.text.strip().split("\n")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n")  # 第一行空行 (CTC blank)
        for l in lines:
            f.write(l.strip() + "\n")
    print(f"✅ Saved keys.txt to {save_path}, total {len(lines)} chars")

if __name__ == "__main__":
    download_keys()
