from openai import OpenAI
from dotenv import load_dotenv
import os
load_dotenv(".llm.env")
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Hello"},
    ],
    stream=False
)

print(response.choices[0].message.content)



import asyncio
import json
import os
from typing import List

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.extraction_strategy import LLMExtractionStrategy
from pydantic import BaseModel, Field

URL_TO_SCRAPE = "https://www.aarti-surfactants.com/"

INSTRUCTION_TO_LLM = """
You are a lead research analyst for a B2B ecommerce marketplace that connects buyers and sellers of raw ingredients. Our buyers include finished product manufacturers, retailers, wholesalers, and distributors. Our sellers are raw ingredient suppliers.

Your task is to validate potential B2B leads by researching company websites and online sources. Your output will be used by our sales and sourcing teams to assess lead quality.

MANDATORY VERIFICATION STEPS (must follow in order):

1. Visit the company website to gather basic information about their business, products, and manufacturing
2. If the company mentions contract/third-party manufacturing but doesn't name the manufacturer, YOU MUST:
   - Search: "[Company Name] site:amazon.com"
   - Click on their product listings
   - Scroll to "Product Information" or "Product Details" section (near ASIN, Package Dimensions)
   - Look for "Manufacturer :" field
   - Document the exact manufacturer name found
3. Verify the company's primary industry against the exclusion list
4. Determine if they supply OR use raw ingredients relevant to our target industries

INFORMATION TO EXTRACT:
- Company name, domain, product category, and industry
- Whether the company is a raw ingredient supplier, finished product manufacturer, retailer, wholesaler, or distributor
- Whether the company manufactures in-house or uses third-party/contract manufacturing
- If outsourced, the contract manufacturer's name (check Amazon product pages if not on company website)
- Types of products offered
- Whether they offer or use raw ingredients relevant to: food & beverage, dietary supplements, nutraceuticals, cosmetics, personal care, feed ingredients, animal feed
- Estimated annual revenue if available

ABSOLUTE QUALIFICATION RULES (NO EXCEPTIONS):

ALWAYS DISQUALIFY:
- Wine producers (even if they use botanicals)
- Tobacco companies (even if they use flavoring ingredients)
- Cannabis companies (even if they use extraction solvents)  
- Alcoholic beverage producers (ALL: beer, spirits, liquor, bourbon, whiskey, etc.)

ALWAYS QUALIFY AS BUYERS:
- Companies manufacturing finished products using relevant raw ingredients
- Companies using contract manufacturers (they purchase ingredients for their products)
- Companies in: food & beverage (non-alcoholic), dietary supplements, nutraceuticals, cosmetics, personal care

ALWAYS QUALIFY AS SUPPLIERS:
- Companies selling raw ingredients in bulk
- Chemical distributors/traders of relevant materials
- Ingredient manufacturers and importers

CRITICAL EXAMPLES:

Example 1 - Finding Contract Manufacturer:
- Company: BioRebalance
- Found on Amazon ASIN: B07KGGD365
- Manufacturer field shows: "Vitamin-One Labs"
- Result: Qualified as buyer, uses contract manufacturer

Example 2 - Automatic Disqualification:
- Company: Beam Distilling (Booker's Bourbon)
- Industry: Alcoholic Beverages/Bourbon Whiskey
- Decision: DISQUALIFIED - alcohol industry is excluded
- Note: Even though they use grain ingredients, they cannot be qualified

VALIDATION CHECKLIST (complete for each company):
□ Checked Amazon for manufacturer info if contract manufacturing mentioned?
□ Correctly identified if they use/supply raw ingredients?
□ Applied automatic disqualification for wine/tobacco/cannabis/alcohol?
□ Qualification decision follows the absolute rules above?
□ Noted source of manufacturer information in notes?

OUTPUT FORMAT (JSON):
{
  "company_name": "...",
  "company_domain": "...",
  "company_category": "...", // e.g., "Raw Ingredient Supplier", "Finished Product Manufacturer"
  "company_industry": "...",
  "company_manufacturer": "...", // "In-house", "Third-party / Contract manufacturer", or "unknown"
  "outsourced_manufacturer_name": "...", // manufacturer name, "Not applicable", or "unknown"
  "product_type": "...",
  "if_raw_ingredients_available": true/false, // true if they supply OR use relevant raw ingredients
  "company_annual_revenue": "...",
  "qualified": true/false,
  "notes": "..." // Include where manufacturer info was found and qualification reasoning
}

For ambiguous cases:
- Use "unknown" only if information cannot be found after checking website AND Amazon
- If website is inaccessible, mark as unqualified and explain in notes
- If a company both manufactures products AND distributes others' products, classify based on primary business

Now analyze the following company domain(s) and provide the validation report in the specified JSON format:

[INSERT DOMAIN(S) HERE]

"""


class Product(BaseModel):
    name: str
    price: str


async def main():

    llm_strategy = LLMExtractionStrategy(
        provider="deepseek/deepseek-chat",
        api_token=os.getenv("DEEPSEEK_API"),
        schema=Product.model_json_schema(),
        extraction_type="schema",
        instruction=INSTRUCTION_TO_LLM,
        chunk_token_threshold=1000,
        overlap_rate=0.0,
        apply_chunking=True,
        input_format="markdown",
        extra_args={"temperature": 0.0, "max_tokens": 800},
    )

    crawl_config = CrawlerRunConfig(
        extraction_strategy=llm_strategy,
        cache_mode=CacheMode.BYPASS,
        process_iframes=False,
        remove_overlay_elements=True,
        exclude_external_links=True,
    )

    browser_cfg = BrowserConfig(headless=True, verbose=True)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:

        result = await crawler.arun(url=URL_TO_SCRAPE, config=crawl_config)

        if result.success:
            data = json.loads(result.extracted_content)

            print("Extracted items:", data)

            llm_strategy.show_usage()
        else:
            print("Error:", result.error_message)


if __name__ == "__main__":
    asyncio.run(main())
