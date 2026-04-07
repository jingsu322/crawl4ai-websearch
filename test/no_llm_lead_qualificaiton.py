import os, json, asyncio, openai
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, \
    DefaultMarkdownGenerator, PruningContentFilter, BFSDeepCrawlStrategy, \
    CosineStrategy, RegexExtractionStrategy  # (RegexExtractionStrategy if needed)

# Setup OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

# Define the B2B prompt template for structuring the output
B2B_PROMPT = """Analyze the following company website content and extract the details below.
Provide the answer as a JSON object with keys:
- company_name
- company_domain
- company_category (the type of business)
- company_industry (the broader industry sector)
- company_manufacturer (whether the company manufactures its products)
- outsourced_manufacturer_name (name of third-party manufacturer if any, else N/A)
- product_type (the main type of products or services)
- if_raw_ingredients_available (true/false if they sell raw ingredients)
- company_annual_revenue (annual revenue or 'N/A' if not found)
- qualified (true/false if this seems like a qualified lead)
- notes (additional observations)

If a value is not explicitly available, use "N/A" or your best inference. Use true/false for booleans. 

Company Website Content:
"""  # The website content will be appended after this.

domains = [
    "https://www.aarti-surfactants.com/",
    # "https://www.drewshoneybees.com/",
    # "https://palmbeachherbalteas.com/"
]

async def process_domain(domain: str):
    # Configure browser (headless) and deep-crawl strategy (depth-first up to 2 levels)
    browser_conf = BrowserConfig(headless=True, verbose=False)
    deep_strategy = BFSDeepCrawlStrategy(max_depth=2, include_external=False)  # crawl within site:contentReference[oaicite:3]{index=3}:contentReference[oaicite:4]{index=4}
    # Use content filter to prune boilerplate and cluster strategy to extract relevant text
    md_generator = DefaultMarkdownGenerator(content_filter=PruningContentFilter(threshold=0.4))
    cluster_strategy = CosineStrategy(
        semantic_filter="company profile products manufacturing industry",
        sim_threshold=0.3,
        top_k=3
    )
    crawl_conf = CrawlerRunConfig(
        deep_crawl_strategy=deep_strategy,
        markdown_generator=md_generator,
        extraction_strategy=cluster_strategy
    )
    # Run the crawler
    async with AsyncWebCrawler(config=browser_conf) as crawler:
        result = await crawler.arun(url=domain, config=crawl_conf)
    
    # Get the relevant text from extraction (clustered content) or fallback to pruned markdown
    text_content = ""
    if result.extracted_content:
        text_content = result.extracted_content  # likely already a summary of relevant sections
    elif result.markdown:
        # Use pruned markdown (main content) if no extracted content is present
        md = result.markdown
        text_content = getattr(md, "fit_markdown", None) or getattr(md, "raw_markdown", "")
    text_content = text_content.strip()
    if not text_content:
        text_content = "No content extracted."
    
    # Call OpenAI API with the B2B prompt and site content
    user_message = B2B_PROMPT + text_content
    response = openai.ChatCompletion.create(
        model="gpt-4", 
        messages=[{"role": "user", "content": user_message}],
        temperature=0
    )
    answer_text = response["choices"][0]["message"]["content"].strip()
    usage = response["usage"]  # e.g. {'prompt_tokens': ..., 'completion_tokens': ..., 'total_tokens': ...}
    
    # Build result object with usage and model response
    result_obj = {
        "company_domain": domain,
        "structured_data": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0)
        }
    }
    # Parse the JSON answer (or handle if already a JSON string)
    try:
        result_obj["structured_data"] = json.loads(answer_text)
    except json.JSONDecodeError:
        result_obj["structured_data"] = answer_text  # if the model didn't strictly output JSON
    
    # Save individual domain output to a file
    safe_name = domain.replace("https://", "").strip().strip("/")
    with open(f"output_{safe_name}.json", "w") as f:
        json.dump(result_obj, f, indent=2)
    return result_obj

async def main():
    results = []
    for domain in domains:
        print(f"Processing {domain} ...")
        try:
            res = await process_domain(domain)
            results.append(res)
        except Exception as e:
            print(f"Error processing {domain}: {e}")
    # Save aggregate results
    with open("internal_search_result.json", "w") as f:
        json.dump(results, f, indent=2)
    print("✅ Crawling and extraction complete. Results saved to internal_search_result.json.")

# Run the asynchronous crawl and OpenAI processing
asyncio.run(main())
