import os
import time
import asyncio
from crawl4ai import CrawlerRunConfig, AsyncWebCrawler, CacheMode
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy

# PDF 生成依赖
import markdown2  # 仅用于把 markdown 转为 HTML（如果需要）
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

def save_pdf_from_markdown(markdown_text: str, output_path: str):
    """
    将 markdown 文本按行写入 PDF，每段空行间隔 12pt
    """
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(output_path)
    story = []
    for line in markdown_text.split("\n"):
        if not line.strip():
            story.append(Spacer(1, 12))
        else:
            story.append(Paragraph(line, styles["Normal"]))
    doc.build(story)

async def basic_deep_crawl():
    """
    PART 1: Basic Deep Crawl with multi-format output (.txt, .md, .pdf)
    """
    print("\n===== BASIC DEEP CRAWL SETUP =====")

    config = CrawlerRunConfig(
        deep_crawl_strategy=BFSDeepCrawlStrategy(max_depth=2, include_external=False),
        scraping_strategy=LXMLWebScrapingStrategy(),
        verbose=True,
    )

    async with AsyncWebCrawler() as crawler:
        start_time = time.perf_counter()
        results = await crawler.arun(url="https://docs.crawl4ai.com", config=config)

        # 按 depth 分组
        pages_by_depth: dict[int, list] = {}
        for result in results:
            depth = result.metadata.get("depth", 0)
            pages_by_depth.setdefault(depth, []).append(result)

        print(f"✅ Crawled {len(results)} pages total")

        # 输出路径
        base_dir = os.path.abspath(".")
        txt_path = os.path.join(base_dir, "basic_deep_crawl_output.txt")
        md_path  = os.path.join(base_dir, "basic_deep_crawl_output.md")
        pdf_path = os.path.join(base_dir, "basic_deep_crawl_output.pdf")

        # 构建内容缓冲
        txt_lines: list[str] = []
        md_lines:  list[str] = []

        # 头部信息
        txt_lines.append("===== BASIC DEEP CRAWL OUTPUT =====")
        txt_lines.append(f"Total pages: {len(results)}")
        txt_lines.append("Target URL: https://docs.crawl4ai.com\n")

        md_lines.append("# Basic Deep Crawl Output")
        md_lines.append(f"**Total Pages:** {len(results)}  ")
        md_lines.append(f"**Target URL:** https://docs.crawl4ai.com\n")

        # 遍历每个 depth
        for depth in sorted(pages_by_depth):
            group = pages_by_depth[depth]
            txt_lines.append(f"--- Depth {depth} ({len(group)} pages) ---")
            md_lines.append(f"## Depth {depth} ({len(group)} pages)\n")

            for result in group:
                url = result.url
                # —— 兼容获取页面内容 ——                
                try:
                    content = result.content  # 优先，如果有的话
                except AttributeError:
                    content = None
                if not content:
                    # 再试 text 或 html
                    content = getattr(result, "text", None) or getattr(result, "html", None) or "[No content]"

                # 截断前 1000 字
                snippet = content[:1000]

                # TXT 段
                txt_lines.append(f"URL: {url}")
                txt_lines.append(f"Depth: {depth}")
                txt_lines.append("--- Page Content ---")
                txt_lines.append(snippet)
                txt_lines.append("")  # 空行

                # MD 段
                md_lines.append(f"### [{url}]({url})")
                md_lines.append(f"- **Depth**: {depth}")
                md_lines.append("```html")
                md_lines.append(snippet)
                md_lines.append("```")
                md_lines.append("")  # 空行

        # 写入 .txt
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(txt_lines))
        print(f"📄 TXT file saved: {txt_path}")

        # 写入 .md
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        print(f"📝 Markdown file saved: {md_path}")

        # 写入 .pdf
        try:
            markdown_text = "\n".join(md_lines)
            save_pdf_from_markdown(markdown_text, pdf_path)
            print(f"📘 PDF file saved: {pdf_path}")
        except Exception as e:
            print(f"⚠️ Failed to write PDF: {e}")

        elapsed = time.perf_counter() - start_time
        print(f"\n✅ Performance: {len(results)} pages in {elapsed:.2f} seconds")

async def run_tutorial():
    print("\n🚀 CRAWL4AI DEEP CRAWLING TUTORIAL 🚀")
    print("======================================")
    print("This tutorial will walk you through deep crawling techniques,\n")

    # 仅调用 basic_deep_crawl 以验证输出
    await basic_deep_crawl()

    print("\n🎉 Tutorial section complete. 🎉")

if __name__ == "__main__":
    asyncio.run(run_tutorial())
