"""
lead_validator.py
=================
Deep‑crawl company domains and validate B2B leads for a raw‑ingredient marketplace.

Usage
-----
python lead_validator.py --domains https://www.aarti-surfactants.com/ https://another-domain.com

Environment
-----------
• Requires `crawl4ai` ≥ 0.9.0 installed with LLM extras:  
  pip install "crawl4ai[all]"
• Set `OPENAI_API_KEY` (and optionally other provider keys) as env vars.

Notes
-----
This script focuses on correctness & clarity over raw throughput.  
For large batches, migrate the deep‑crawl portion to `arun_many()` with a dispatcher as shown in the Crawl4AI docs.
"""

import asyncio
import argparse
import json
import os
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
# Constants & helper utilities
# ---------------------------------------------------------------------------

KEYWORDS = [
    "raw ingredient", "supplier", "manufacturing", "surfactant",
    "cosmetic", "personal care", "nutraceutical", "protein",
    "food ingredient", "emulsifier", "distributor",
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
    "Given the aggregated website content below, fill in the JSON according to the provided schema.\n"
    "If data cannot be determined, use 'unknown'.\n"
    "Disqualify companies involved primarily in wine, tobacco, or cannabis.\n"
    "Return *only* valid JSON, no additional text."
)

# Low‑temperature, deterministic model configuration
LLM_CFG = LLMConfig(
    provider="openai/gpt-4o-mini",
    temperature=0.0,
    max_tokens=1024,
)

# Deep‑crawl configuration helpers

def make_deep_crawl_config(max_depth: int = 1) -> CrawlerRunConfig:
    """Return a CrawlerRunConfig customised for lead validation."""
    deep_strategy = BFSDeepCrawlStrategy(
        max_depth=max_depth,
        include_external=False,
        url_scorer=KeywordRelevanceScorer(keywords=KEYWORDS, weight=1.0),
        filter_chain=FilterChain([
            URLPatternFilter(patterns=["*.html", "*/about*", "*/product*", "*/products*", "*/services*"]),
        ]),
        max_pages=15,
    )

    md_generator = DefaultMarkdownGenerator(
        content_filter=PruningContentFilter(threshold=0.55),
    )

    return CrawlerRunConfig(
        deep_crawl_strategy=deep_strategy,
        markdown_generator=md_generator,
        cache_mode=CacheMode.BYPASS,
        stream=False,  # Collect all pages before summarising
        word_count_threshold=30,
    )


def aggregate_markdown(results) -> str:
    """Concatenate fit_markdown (or raw) from crawl results into one text blob."""
    parts = []
    for r in results:
        md = r.markdown.fit_markdown if r.markdown and r.markdown.fit_markdown else (
            r.markdown.raw_markdown if r.markdown else ""
        )
        parts.append(md)
    return "\n\n".join(parts)


async def validate_domain(domain: str) -> Dict[str, Any]:
    """Deep‑crawl *domain* and return validation dict with token usage."""
    browser_cfg = BrowserConfig(headless=True, text_mode=True)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        # 1️⃣ Deep crawl & aggregate content
        crawl_cfg = make_deep_crawl_config(max_depth=1)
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

        # 2️⃣ Run LLM extraction on aggregated markdown
        extraction_strategy = LLMExtractionStrategy(
            llm_config=LLM_CFG,
            schema=SCHEMA,
            extraction_type="schema",
            instruction=LLM_PROMPT,
            input_format="fit_markdown",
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

        response_json = json.loads(llm_result.extracted_content)

        # 3️⃣ Token accounting via usage tracker
        usage = (
            extraction_strategy.usage_tracker.to_dict()  # type: ignore[attr-defined]
            if hasattr(extraction_strategy, "usage_tracker") and extraction_strategy.usage_tracker
            else {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )

        return {
            "domain": domain,
            "usage": usage,
            "response": response_json,
        }


async def main(domains: List[str]):
    tasks = [validate_domain(d) for d in domains]
    results = await asyncio.gather(*tasks)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate B2B leads via deep crawling.")
    parser.add_argument(
        "--domains",
        nargs="+",
        required=True,
        help="Space‑separated list of company domains (with scheme)",
    )
    args = parser.parse_args()

    try:
        asyncio.run(main(args.domains))
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting…")
