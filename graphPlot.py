import arxiv
import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import umap
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Modern color palette for categories
COLOR_MAP = {
    'physics': '#e53533',
    'astro-ph': '#e84723',
    'cond-mat': '#eb5f13',
    'gr-qc': '#f17a26',
    'hep': '#ffaa38',
    'math-ph': '#4f9d1f',
    'nlin': '#329a02',
    'nucl': '#249a22',
    'quant-ph': '#1b9a42',
    'math': '#009392',
    'cs': '#048bbb',
    'q-bio': '#097be9',
    'q-fin': '#3862cc',
    'stat': '#6353bf',
    'eess': '#be49af',
    'econ': '#bc3f9e'
}

def get_main_category(categories):
    """Extract main category from paper categories"""
    if not categories:
        return 'unknown'
    main_cat = categories[0].split('.')[0]
    if main_cat.startswith('hep'):
        return 'hep'
    return main_cat

def create_paper_network(max_results=1000):
    """Create network of papers with semantic layout"""
    print("Fetching papers from arXiv...")
    
    # Query arXiv for papers across different categories
    client = arxiv.Client(page_size=100, delay_seconds=1)
    papers = []
    
    # Query multiple categories to get a diverse dataset
    categories = ['physics', 'cs', 'math', 'q-bio', 'q-fin', 'stat']
    for category in tqdm(categories):
        search = arxiv.Search(
            query=f"cat:{category}",
            max_results=max_results // len(categories)
        )
        papers.extend(list(client.results(search)))
    
    print(f"Processing {len(papers)} papers...")
    
    # Extract paper information
    titles = [paper.title for paper in papers]
    abstracts = [paper.summary for paper in papers]
    categories = [get_main_category(paper.categories) for paper in papers]
    
    # Calculate semantic similarity
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(abstracts)
    
    # Use UMAP for dimensionality reduction
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        metric='cosine'
    )
    
    embeddings = reducer.fit_transform(tfidf_matrix)
    
    return titles, categories, embeddings

def visualize_network(titles, categories, embeddings, output_file='arxiv_network.png'):
    """Create high-resolution visualization"""
    print("Generating visualization...")
    
    # Setup the plot with a clean, modern style
    plt.figure(figsize=(20, 20), facecolor='white')
    
    # Set style parameters manually
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.edgecolor'] = '#dddddd'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.color'] = '#dddddd'
    plt.rcParams['grid.linestyle'] = '--'
    
    # Create scatter plot
    for cat in set(categories):
        mask = [c == cat for c in categories]
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[COLOR_MAP.get(cat, '#gray')],
            label=cat,
            alpha=0.6,
            s=50
        )
    
    # Add minimal connecting lines between nearby points
    for i in range(len(embeddings)):
        distances = np.linalg.norm(embeddings - embeddings[i], axis=1)
        nearest = np.argsort(distances)[1:4]  # Connect to 3 nearest neighbors
        for j in nearest:
            plt.plot(
                [embeddings[i, 0], embeddings[j, 0]],
                [embeddings[i, 1], embeddings[j, 1]],
                color='#cccccc',
                alpha=0.1,
                linewidth=0.5
            )
    
    # Customize plot appearance
    plt.title('arXiv Papers Network', fontsize=24, pad=20)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.axis('off')
    
    # Add a subtle grid
    plt.grid(True, alpha=0.2, linestyle='--')
    
    # Tight layout and save
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Visualization saved as {output_file}")

if __name__ == "__main__":
    titles, categories, embeddings = create_paper_network(max_results=2000)
    visualize_network(titles, categories, embeddings)