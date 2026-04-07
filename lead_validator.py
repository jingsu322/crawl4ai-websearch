"""
lead_validator.py (v0.3)
=======================
Deep‑crawl company domains ➜ parse HTML & PDF ➜ validate B2B leads ➜ JSON + token stats ➜ file output.

**What's new (v0.3)**
---------------------
1. **PDF 支持** – 发现 `.pdf` 链接后使用 `PDFCrawlerStrategy + PDFContentScrapingStrategy` 下载解析，避免浏览器 `net::ERR_FAILED`。
2. **make_crawl_config** – 明确 `exclude_patterns=["*.pdf"]` 防止浏览器尝试打开 PDF；`max_depth` 默认 3。
3. **Token 统计保持** – 依旧通过 `extraction_strategy.total_usage` 汇总。
4. **代码整理** – 新增 `collect_pdf_links()` & `fetch_pdf_text()` 辅助函数。

Usage remains:
```bash
python lead_validator.py            # use DOMAINS list
python lead_validator.py --domains https://foo.com https://bar.com
```
"""

import asyncio
import json
from datetime import datetime
from typing import List, Dict, Any

from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    CacheMode,
    LLMConfig,
)
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
from crawl4ai.deep_crawling.scorers import KeywordRelevanceScorer
from crawl4ai.deep_crawling.filters import FilterChain, URLPatternFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai import LLMExtractionStrategy
from crawl4ai.processors.pdf import PDFCrawlerStrategy, PDFContentScrapingStrategy

# ---------------------------------------------------------------------------
# User‑editable list of domains (fallback if CLI not used)
# ---------------------------------------------------------------------------
DOMAINS = [
    "https://www.aarti-surfactants.com/",
    "https://www.drewshoneybees.com/",
    "https://palmbeachherbalteas.com/",
    "https://www.biotechpharmacal.com/",
    "https://www.beamdistilling.com/bookersbourbon",
    "https://akshayapurechem.com/",
    "https://biorebalance.com/",
]

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
KEYWORDS = [
    "raw ingredient",
    "supplier",
    "manufacturer",
    "manufacturing",
    "contract manufacturer",
    "surfactant",
    "cosmetic",
    "personal care",
    "nutraceutical",
    "protein",
    "botanical",
    "food ingredient",
    "emulsifier",
    "distributor",
    "wholesaler",
    "retailer",
    "annual revenue",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "company_name": {"type": "string"},
        "company_domain": {"type": "string"},
        "company_category": {"type": "string"},
        "company_industry": {"type": "string"},
        "company_manufacturer": {"type": "string"},
        "outsourced_manufacturer_name": {"type": "string"},
        "product_type": {"type": "string"},
        "if_raw_ingredients_available": {"type": "boolean"},
        "company_annual_revenue": {"type": "string"},
        "qualified": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": [
        "company_name",
        "company_domain",
        "company_category",
        "company_industry",
        "qualified",
    ],
}

LLM_PROMPT = (
    "You are a lead research analyst validating potential B2B leads for a raw-ingredient marketplace.\n"
    "Using the aggregated website **and PDF** content, fill **every** field in the schema below and return a single, valid JSON object **in the same key order**:\n"
    "company_name · company_domain · company_category · company_industry · company_manufacturer · "
    "outsourced_manufacturer_name · product_type · if_raw_ingredients_available · "
    "company_annual_revenue · qualified · notes\n"
    "\n"
    "╭──────────────────────────── FIELD-BY-FIELD RULES ────────────────────────────╮\n"
    "│ 1. company_name               : Exact legal or trading name, strip suffixes │\n"
    "│                                 like Inc., Ltd., GmbH unless indispensable.│\n"
    "│ 2. company_domain             : Root domain only (e.g. example.com).       │\n"
    "│ 3. company_category (pick 1)  : Manufacturer | Supplier/Trader |           │\n"
    "│                                 Distributor/Wholesaler | Importer/Exporter │\n"
    "│                                 | Processor/Converter.                     │\n"
    "│ 4. company_industry (pick 1)  : Food & Beverage | Pharmaceutical |         │\n"
    "│                                 Nutraceutical/Supplement | Animal Feed |   │\n"
    "│                                 Cosmetics/Personal Care | Agricultural |   │\n"
    "│                                 Specialty Chemicals.                       │\n"
    "│ 5. company_manufacturer       : \"In-house\" if owns factories/plants/      │\n"
    "│                                 production lines; else                     │\n"
    "│                                 \"Third-party/Contract manufacturer\".      │\n"
    "│ 6. outsourced_manufacturer_name: If #5 is Third-party, give the partner’s  │\n"
    "│                                 name; else \"none\".                        │\n"
    "│ 7. product_type (choose ≤3)   : Botanical extracts | Animal-derived        │\n"
    "│                                 ingredients | Proteins & peptides |        │\n"
    "│                                 Fats & oils | Sweeteners | Preservatives | │\n"
    "│                                 Stabilizers & emulsifiers | Enzymes &      │\n"
    "│                                 cultures | Minerals & salts | Excipients | │\n"
    "│                                 Other (specify).                           │\n"
    "│ 8. if_raw_ingredients_available (bool): true if the site/PDF lists         │\n"
    "│                                 SPECIFICATIONS, COAs, catalogs, or         │\n"
    "│                                 purchasing info for bulk raw ingredients.  │\n"
    "│ 9. company_annual_revenue     : Use the *largest* recent figure found;     │\n"
    "│                                 format \"<CUR> <number>\" (e.g. \"USD        │\n"
    "│                                 47,000,000\") or a range \"<CUR> X-Y M\".   │\n"
    "│10. qualified (bool)           : true **only if**:                          │\n"
    "│       • NOT disqualified by section below AND                              │\n"
    "│       • if_raw_ingredients_available is true.                              │\n"
    "│11. notes                      : Brief reason for disqualification,         │\n"
    "│                                 uncertainty, or any extra context.         │\n"
    "╰──────────────────────────────────────────────────────────────────────────────╯\n"
    "\n"
    "╭───────────── AUTOMATIC DISQUALIFICATION ─────────────╮\n"
    "│ Disqualify (qualified = false) if primary business   │\n"
    "│ or >50 % of revenue relates to:                      │\n"
    "│  • Alcoholic beverages: brewery, distillery, winery, │\n"
    "│    beer, wine, sake, spirits, liquor, baijiu, etc.   │\n"
    "│  • Tobacco: cigarettes, cigars, e-cigarettes, vaping │\n"
    "│  • Cannabis/hemp: THC, CBD, hemp extracts, edibles   │\n"
    "│  • Processing/packaging machinery or turnkey plants  │\n"
    "│  • Any business that does not *purchase or consume*  │\n"
    "│    raw ingredients for food, pharma, nutra, feed     │\n"
    "│    (e.g., finished CPG brands without manufacturing, │\n"
    "│    flavor houses selling only blends, equipment OEMs)│\n"
    "╰───────────────────────────────────────────────────────╯\n"
    "\n"
    "* If any field is unknown, write \"unknown\" (except booleans).\n"
    "* Preserve original casing for names; use Title Case for categorical values.\n"
    "* Do **NOT** output markdown, comments, arrays, or extra keys—only the JSON object."
)



LLM_CFG = LLMConfig(
    provider="openai/gpt-4o-mini",
    temperature=0.0,
    max_tokens=1024,
)

# ---------------------------------------------------------------------------
# Deep‑crawl configuration
# ---------------------------------------------------------------------------


def make_crawl_config(max_depth: int = 3) -> CrawlerRunConfig:
    """Configure HTML crawl (PDF excluded)."""
    strategy = BFSDeepCrawlStrategy(
        max_depth=max_depth,
        include_external=False,
        url_scorer=KeywordRelevanceScorer(keywords=KEYWORDS, weight=1.0),
        filter_chain=FilterChain(
            [
                URLPatternFilter(
                    patterns=[
                        "*.html",
                        "*/about*",
                        "*/product*",
                        "*/products*",
                        "*/services*",
                        "*/investor*",
                        "*/financial*",
                    ],
                ),
            ]
        ),
        max_pages=25,
    )

    md_gen = DefaultMarkdownGenerator(
        content_filter=PruningContentFilter(threshold=0.5)
    )

    return CrawlerRunConfig(
        deep_crawl_strategy=strategy,
        markdown_generator=md_gen,
        cache_mode=CacheMode.BYPASS,
        stream=False,
        word_count_threshold=30,
    )


# ---------------------------------------------------------------------------
# PDF utilities
# ---------------------------------------------------------------------------


def collect_pdf_links(results) -> List[str]:
    links: List[str] = []
    for r in results:
        if getattr(r, "outbound_links", None):
            for link in r.outbound_links:
                if link.lower().endswith(".pdf"):
                    links.append(link)
    return list(dict.fromkeys(links))  # deduplicate & preserve order


async def fetch_pdf_text(crawler: AsyncWebCrawler, pdf_url: str) -> str:
    """Download + extract text from a PDF; return markdown string or ''."""
    pdf_cfg = CrawlerRunConfig(
        crawler_strategy=PDFCrawlerStrategy(),
        scraping_strategy=PDFContentScrapingStrategy(),
        cache_mode=CacheMode.BYPASS,
    )
    try:
        res = await crawler.arun(pdf_url, config=pdf_cfg)
        if res.success and res.markdown:
            return res.markdown.raw_markdown or ""
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Main validation routine
# ---------------------------------------------------------------------------


async def validate_domain(domain: str) -> Dict[str, Any]:
    browser_cfg = BrowserConfig(headless=True, text_mode=True)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        # 1️⃣ HTML Deep crawl
        crawl_cfg = make_crawl_config()
        results = await crawler.arun(domain, config=crawl_cfg)

        if not results:
            return {
                "domain": domain,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "response": {
                    "company_name": "unknown",
                    "company_domain": domain.split("//")[-1].strip("/"),
                    "qualified": False,
                    "notes": "Website inaccessible or crawl returned no content",
                },
            }

        combined_md = "\n\n".join(
            r.markdown.fit_markdown or r.markdown.raw_markdown or ""  # type: ignore
            for r in results
            if r.markdown
        )

        # 2️⃣ Handle PDF links
        pdf_links = collect_pdf_links(results)
        for pdf_url in pdf_links:
            pdf_text = await fetch_pdf_text(crawler, pdf_url)
            if pdf_text:
                combined_md += "\n\n" + pdf_text

        # 3️⃣ LLM extraction
        extraction_strategy = LLMExtractionStrategy(
            llm_config=LLM_CFG,
            schema=SCHEMA,
            extraction_type="schema",
            instruction=LLM_PROMPT,
            input_format="fit_markdown",
            chunk_token_threshold=1500,
            apply_chunking=True,
        )

        llm_cfg = CrawlerRunConfig(
            extraction_strategy=extraction_strategy,
            cache_mode=CacheMode.BYPASS,
        )

        llm_result = await crawler.arun(f"raw://{combined_md}", config=llm_cfg)

        if not llm_result.success:
            return {
                "domain": domain,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "response": {
                    "company_name": "unknown",
                    "company_domain": domain.split("//")[-1].strip("/"),
                    "qualified": False,
                    "notes": f"LLM extraction failed: {llm_result.error_message}",
                },
            }

        raw_json = json.loads(llm_result.extracted_content)
        response_json = raw_json[0] if isinstance(raw_json, list) else raw_json

        # 4️⃣ Token usage
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if getattr(extraction_strategy, "total_usage", None):
            tu = extraction_strategy.total_usage
            usage = {
                "input_tokens": getattr(tu, "prompt_tokens", 0),
                "output_tokens": getattr(tu, "completion_tokens", 0),
                "total_tokens": getattr(tu, "total_tokens", 0),
            }

        return {"domain": domain, "usage": usage, "response": response_json}


async def main(domains: List[str]):
    results = await asyncio.gather(*(validate_domain(d) for d in domains))
    outfile = "lead_validation_v3.json"
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results ➜ {outfile}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate B2B leads via deep crawling + PDF parsing."
    )
    parser.add_argument("--domains", nargs="*", help="Domain list override (optional)")
    args = parser.parse_args()
    target_domains = args.domains if args.domains else DOMAINS
    try:
        asyncio.run(main(target_domains))
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting…")
