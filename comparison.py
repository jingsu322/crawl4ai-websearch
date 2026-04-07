import json
import pandas as pd
import numpy as np
import os

# File paths
crawl4ai_file = '/Users/jsu_m3/Desktop/AIWorkSpace/crawl4ai-websearch/lead_validation_v21.json'
openai_file = '/Users/jsu_m3/Desktop/AIWorkSpace/openai-websearch/cleaned_results.json'

# Load JSON data
with open(crawl4ai_file, 'r', encoding='utf-8') as f:
    crawl4ai = json.load(f)
with open(openai_file, 'r', encoding='utf-8') as f:
    openai_data = json.load(f)

# Build response comparison table
rows = []
for c in crawl4ai:
    domain = c['domain']
    # Find matching domain in OpenAI data
    o = next((item for item in openai_data if item['domain'] == domain), None)
    if not o:
        continue
    # Fields to compare
    fields = set(c['response'].keys()) | set(o['response'].keys())
    for field in sorted(fields):
        val_c = c['response'].get(field, np.nan)
        val_o = o['response'].get(field, np.nan)
        rows.append({
            'domain': domain,
            'field': field,
            'crawl4ai': val_c,
            'openai_o3': val_o,
            'match': val_c == val_o
        })

df_response_compare = pd.DataFrame(rows)

# Build usage comparison table
usage_rows = []
for c in crawl4ai:
    domain = c['domain']
    o = next((item for item in openai_data if item['domain'] == domain), None)
    usage_rows.append({
        'domain': domain,
        'input_crawl4ai': c['usage']['input_tokens'],
        'input_openai': o['usage']['input_tokens'] if o else np.nan,
        'output_crawl4ai': c['usage']['output_tokens'],
        'output_openai': o['usage']['output_tokens'] if o else np.nan,
        'total_crawl4ai': c['usage']['total_tokens'],
        'total_openai': o['usage']['total_tokens'] if o else np.nan,
    })

df_usage_compare = pd.DataFrame(usage_rows)
# Calculate differences
df_usage_compare['input_diff'] = df_usage_compare['input_openai'] - df_usage_compare['input_crawl4ai']
df_usage_compare['output_diff'] = df_usage_compare['output_openai'] - df_usage_compare['output_crawl4ai']
df_usage_compare['total_diff'] = df_usage_compare['total_openai'] - df_usage_compare['total_crawl4ai']

# Aggregate usage & cost projections
# Rates
rates = {
    'crawl4ai': {'input': 0.25, 'output': 1.50},  # USD per 1M tokens
    'openai_o3': {'input': 2.00, 'output': 8.00},
}

# Compute cost per row
df_usage_compare['cost_crawl4ai'] = (df_usage_compare['input_crawl4ai'] / 1e6 * rates['crawl4ai']['input'] +
                                     df_usage_compare['output_crawl4ai'] / 1e6 * rates['crawl4ai']['output'])
df_usage_compare['cost_openai_o3'] = (df_usage_compare['input_openai'] / 1e6 * rates['openai_o3']['input'] +
                                      df_usage_compare['output_openai'] / 1e6 * rates['openai_o3']['output'])

# Compute averages
avg_usage = {
    'avg_input_crawl4ai': df_usage_compare['input_crawl4ai'].mean(),
    'avg_output_crawl4ai': df_usage_compare['output_crawl4ai'].mean(),
    'avg_total_crawl4ai': df_usage_compare['total_crawl4ai'].mean(),
    'avg_input_openai': df_usage_compare['input_openai'].mean(),
    'avg_output_openai': df_usage_compare['output_openai'].mean(),
    'avg_total_openai': df_usage_compare['total_openai'].mean(),
}

avg_cost = {
    'avg_cost_crawl4ai': df_usage_compare['cost_crawl4ai'].mean(),
    'avg_cost_openai_o3': df_usage_compare['cost_openai_o3'].mean(),
}

# Project cost for 1000 companies
projection = {
    'projected_cost_1000_crawl4ai': avg_cost['avg_cost_crawl4ai'] * 1000,
    'projected_cost_1000_openai_o3': avg_cost['avg_cost_openai_o3'] * 1000,
}

# Display tables
# import ace_tools as tools
# tools.display_dataframe_to_user(name="Response Field Comparison", dataframe=df_response_compare)
# tools.display_dataframe_to_user(name="Usage Comparison", dataframe=df_usage_compare)
# tools.display_dataframe_to_user(name="Average Usage Stats", dataframe=pd.DataFrame([avg_usage]))
# tools.display_dataframe_to_user(name="Average Cost & Projections", dataframe=pd.DataFrame([{**avg_cost, **projection}]))

df_response_compare.to_csv('response_compare.csv', index=False)
df_usage_compare.to_csv('usage_compare.csv', index=False)

pd.DataFrame([avg_usage]).to_csv('avg_usage.csv', index=False)
pd.DataFrame([{**avg_cost, **projection}]).to_csv('avg_cost.csv', index=False)