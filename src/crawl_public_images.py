# src/crawl_public_images.py
from pathlib import Path
from icrawler.builtin import BaiduImageCrawler  # 改用 Bing，避免 Google 访问不了

from label_map import CLASS_NAMES

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "flower_photos"

# 每类的搜索关键词，可按需改成中文或更具体的短语
KEYWORDS = {
    "daisy": "daisy flower",
    "dandelion": "dandelion flower",
    "roses": "rose flower",
    "sunflowers": "sunflower flower",
    "tulips": "tulip flower",
}

# 先用小数量测试，确认能下载再调大
MAX_NUM_PER_CLASS = 4000


def crawl_for_class(cls: str, keyword: str, max_num: int = 200):
    out_dir = DATA_DIR / cls
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 爬取 {cls} ({keyword})，保存到 {out_dir}")
    crawler = BaiduImageCrawler(storage={"root_dir": str(out_dir)})
    crawler.crawl(
        keyword=keyword,
        max_num=max_num,
        file_idx_offset=0,
    )


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for cls in CLASS_NAMES:
        (DATA_DIR / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASS_NAMES:
        keyword = KEYWORDS.get(cls, cls)
        crawl_for_class(cls, keyword, MAX_NUM_PER_CLASS)

    print("[INFO] 爬虫抓取完成，请手动检查并删除不相关/质量差的图片。")


if __name__ == "__main__":
    main()
