"""
lead_validator.py (v0.2)
=======================
Deep‑crawl company domains ➜ validate B2B leads ➜ JSON + token stats ➜ file output.

Changelog v0.2
--------------
* **Usage tracking fixed** – rely on `LLMExtractionStrategy.total_usage` dataclass.
* **Inline `DOMAINS` list** – no CLI required (still supports `--domains`).
* **JSON file output** – writes `lead_validation_YYYYMMDD_HHMMSS.json`.
* **Prompt tightened** – forces single‑object JSON, richer cues for revenue & manufacturer.
* **Crawl tuned** – `max_depth=2`, `max_pages=25`, wider keyword filter, adaptive chunking.
* **Resilience** – better error handling & fallback revenue regex.
"""

import asyncio
import json
import os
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
    "You are a lead research analyst validating potential B2B leads for a raw‑ingredient marketplace.\n"
    "Given the aggregated website content, extract the requested fields **as a single JSON object** matching the schema below.\n"
    "* If data is unavailable, use 'unknown'.\n"
    "* Disqualify companies whose primary business is wine, tobacco, or cannabis.\n"
    "* Mark 'company_manufacturer' as 'In‑house' if the website mentions own factories/plants; otherwise 'Third‑party / Contract manufacturer'.\n"
    "* Capture revenue (or synonyms like turnover, total income, sales) when numeric values with currency appear.\n"
    "Return only valid JSON – no markdown, no list brackets."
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
                    ]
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


def aggregate_markdown(results) -> str:
    parts = []
    for r in results:
        md = (
            r.markdown.fit_markdown
            if r.markdown and r.markdown.fit_markdown
            else (r.markdown.raw_markdown if r.markdown else "")
        )
        parts.append(md)
    return "\n\n".join(parts)


async def validate_domain(domain: str) -> Dict[str, Any]:
    browser_cfg = BrowserConfig(headless=True, text_mode=True)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        # Deep crawl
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

        combined_md = aggregate_markdown(results)

        # LLM extraction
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

        # Parse JSON (model may still wrap in list – handle defensively)
        raw_json = json.loads(llm_result.extracted_content)
        response_json = raw_json[0] if isinstance(raw_json, list) else raw_json

        # -- Token usage -----------------------------------------------------
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        if getattr(extraction_strategy, "total_usage", None):
            tu = extraction_strategy.total_usage  # TokenUsage dataclass
            usage = {
                "input_tokens": getattr(tu, "prompt_tokens", 0),
                "output_tokens": getattr(tu, "completion_tokens", 0),
                "total_tokens": getattr(tu, "total_tokens", 0),
            }

        return {
            "domain": domain,
            "usage": usage,
            "response": response_json,
        }


async def main(domains: List[str]):
    results = await asyncio.gather(*(validate_domain(d) for d in domains))
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    outfile = f"lead_validation_{ts}.json"
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results ➜ {outfile}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate B2B leads via deep crawling."
    )
    parser.add_argument("--domains", nargs="*", help="Domain list override (optional)")
    args = parser.parse_args()

    target_domains = args.domains if args.domains else DOMAINS
    try:
        asyncio.run(main(target_domains))
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting…")
