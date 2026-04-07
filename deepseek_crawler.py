import os
import asyncio
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from crawl4ai import CrawlerRunConfig, AsyncWebCrawler, CacheMode, BrowserConfig, LLMConfig
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.deep_crawling import BestFirstCrawlingStrategy
from crawl4ai.deep_crawling.filters import (
    FilterChain,
    URLPatternFilter,
    DomainFilter,
    ContentTypeFilter,
    ContentRelevanceFilter,
    SEOFilter,
)
from crawl4ai.deep_crawling.scorers import KeywordRelevanceScorer
from crawl4ai.extraction_strategy import LLMExtractionStrategy

load_dotenv(".llm.env")

class CompanyInfo(BaseModel):
    company_name: str
    company_domain: str
    company_category: str
    company_industry: str
    company_manufacturer: str
    outsourced_manufacturer_name: str
    product_type: str
    if_raw_ingredients_available: bool
    company_annual_revenue: str
    qualified: bool
    notes: str

INSTRUCTION_TO_LLM = """
Task: Validate potential B2B leads by researching company websites and online sources.

Role: You are a lead research analyst for a B2B ecommerce marketplace that connects buyers and sellers of raw ingredients. Our buyers include finished product manufacturers, retailers, wholesalers, and distributors. Our sellers are raw ingredient suppliers.

Audience: Your output will be used by our sales and sourcing teams to assess lead quality.

Context: You will be provided with a company domain. Visit the company’s website and other credible sources to gather and infer key information.

Steps:

Identify and extract:

Company name, domain, product category, and industry
Whether the company is a raw ingredient supplier, finished product manufacturer, retailer, wholesaler, or distributor
Whether the company manufactures its own products or uses a third party (contract manufacturer)
If outsourced, try to identify the name of the contract manufacturer (if publicly available)
Types of products offered (e.g., botanical extracts, emulsifiers, protein powders, skincare bases)
Whether they offer or use raw ingredients relevant to these industries: food & beverage, dietary supplements, nutraceuticals, cosmetics, personal care, feed ingredients, animal feed
Estimated annual revenue if available
Qualification logic:

Qualify companies if they are in relevant industries and function as suppliers, manufacturers, retailers, wholesalers, or distributors
Do not disqualify a company just because they don’t manufacture—as long as they use relevant raw ingredients, they should be qualified
Disqualify companies primarily in wine, tobacco, or cannabis
Mark as unqualified if data is insufficient or they fall outside the target industries
Handling Ambiguity:

Use "unknown" if a field cannot be determined
Use "qualified": false and explain in "notes" if the website is inaccessible or if the company doesn't meet criteria
Output Format (JSON):
{
"company_name": "...",
"company_domain": "...",
"company_category": "...",
"company_industry": "...",
"company_manufacturer": "...",              // e.g., "In-house", "Third-party / Contract manufacturer", "unknown"
"outsourced_manufacturer_name": "...",     // e.g., "ABC Contract Mfg", or "unknown"
"product_type": "...",                     // e.g., "Botanical Extracts", "Proteins", "Skincare bases"
"if_raw_ingredients_available": true/false,
"company_annual_revenue": "...",
"qualified": true/false,
"notes": "..."                              // Optional: explanation or findings
}

Input:
company_domain: {{insert domain here}}
"""

async def run_deepseek_crawler(
    seed_urls: list[str],
    include_patterns: list[str] = None,
    exclude_patterns: list[str] = None,
    max_depth: int = 4
):
    include_patterns = include_patterns or ["/about", "/products", "/news"]
    exclude_patterns = exclude_patterns or [r"\.pdf$", "logout"]

    filter_chain = FilterChain([
        URLPatternFilter(patterns=include_patterns),
        DomainFilter(),
        ContentTypeFilter(allowed_types=["text/html"]),
        # ContentRelevanceFilter(minimum_word_count=100),
        ContentRelevanceFilter(min_words=100),
        SEOFilter(threshold=0.3, keywords=["manufacturer", "raw ingredient", "B2B", "contract", "supplier"]),
    ])

    scorer = KeywordRelevanceScorer(keywords=[
        "raw ingredient", "supplier", "distributor", "manufacturer", "contract manufacturer"
    ])

    deep_crawl_strategy = BestFirstCrawlingStrategy(
        max_depth=max_depth,
        include_external=False,
        url_scorer=scorer,
        filter_chain=filter_chain,
        max_pages=30,
    )

    content_strategy = LXMLWebScrapingStrategy()

    llm_strategy = LLMExtractionStrategy(
        llm_config=LLMConfig(
            provider="deepseek/deepseek-chat",
            api_token=os.getenv("DEEPSEEK_API_KEY")
        ),
        schema=CompanyInfo.model_json_schema(),
        extraction_type="schema",
        instruction=INSTRUCTION_TO_LLM,
        chunk_token_threshold=1500,
        overlap_rate=0.2,
        apply_chunking=True,
        input_format="text",
        extra_args={"temperature": 0.1, "max_tokens": 1000, "top_p": 1.0},
    )

    browser_cfg = BrowserConfig(headless=True, verbose=False)

    crawl_config = CrawlerRunConfig(
        seed_urls=seed_urls,
        deep_crawl_strategy=deep_crawl_strategy,
        content_scraping_strategy=content_strategy,
        extraction_strategy=llm_strategy,
        cache_mode=CacheMode.BYPASS,
        process_iframes=False,
        remove_overlay_elements=True,
        exclude_external_links=False,
        verbose=True,
        max_link_depth=max_depth,
    )

    results = []

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        for url in seed_urls:
            print(f"\n--- Crawling {url} ---")
            result = await crawler.arun(url=url, config=crawl_config)
            if result.success:
                try:
                    data = json.loads(result.extracted_content)
                    print("✅ Extracted:", data)
                    results.append(data)
                except json.JSONDecodeError as e:
                    print(f"⚠️ JSON parse error for {url}: {e}")
            else:
                print(f"❌ Error on {url}: {result.error_message}")

    print("\n=== 📊 LLM Token Usage Summary ===")
    llm_strategy.show_usage()

    with open("company_info_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    domains = ["https://www.aarti-surfactants.com/"]
    asyncio.run(run_deepseek_crawler(seed_urls=domains))
