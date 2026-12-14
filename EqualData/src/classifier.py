import pandas as pd

def load_dudh(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

def categorize_text(input_text, dudh_text):
    articles = {}
    lines = dudh_text.splitlines()
    current_article = None

    for line in lines:
        if line.startswith("Artículo"):
            current_article = line.strip()
            articles[current_article] = []
        elif current_article:
            articles[current_article].append(line.strip())

    categorized_articles = []
    for article, content in articles.items():
        if any(keyword in input_text for keyword in content):
            categorized_articles.append(article)

    return categorized_articles

def main():
    dudh_text = load_dudh('data/DUDH.txt')
    input_text = "Aquí va el texto que se desea categorizar."
    categories = categorize_text(input_text, dudh_text)
    print("Categorías encontradas:", categories)

if __name__ == "__main__":
    main()