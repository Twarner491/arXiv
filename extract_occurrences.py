import arxiv
import time
import sys
import pandas as pd
from datetime import datetime
from collections import defaultdict

def get_arxiv_results(query, year):
    """
    Query arXiv API for paper counts by year
    """
    client = arxiv.Client(page_size=100, delay_seconds=3)
    search = arxiv.Search(
        query=f'"{query}" AND submittedDate:[{year}0101 TO {year}1231]',
        max_results=10000
    )
    
    try:
        results = list(client.results(search))
        return len(results)
    except Exception as e:
        print(f"Error querying arXiv for year {year}: {str(e)}")
        return 0

def get_range(search_term, start_date, end_date):
    results = []
    current_year = datetime.now().year
    end_date = min(end_date, current_year)
    
    print("Collecting data from arXiv...")
    print("year,results")
    
    for year in range(start_date, end_date + 1):
        num_results = get_arxiv_results(search_term, year)
        results.append({'year': year, 'results': num_results})
        print(f"{year},{num_results}")
        time.sleep(3)  # Be nice to arXiv API
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('out.csv', index=False)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python extract_occurrences.py '<search term>' <start date> <end date>")
    else:
        search_term = sys.argv[1]
        start_date = int(sys.argv[2])
        end_date = int(sys.argv[3])
        get_range(search_term, start_date, end_date)
