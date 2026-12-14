import unittest
from src.classifier import categorize_text

class TestClassifier(unittest.TestCase):

    def setUp(self):
        self.articles = {
            1: "Todos los seres humanos nacen libres e iguales en dignidad y derechos...",
            2: "Toda persona tiene los derechos y libertades proclamados en esta Declaración...",
            3: "Todo individuo tiene derecho a la vida, a la libertad y a la seguridad de su persona...",
            # Add more articles as needed
        }

    def test_categorize_text_article_1(self):
        text = "Todos los seres humanos nacen libres e iguales."
        expected_article = 1
        result = categorize_text(text, self.articles)
        self.assertEqual(result, expected_article)

    def test_categorize_text_article_2(self):
        text = "Toda persona tiene derechos y libertades."
        expected_article = 2
        result = categorize_text(text, self.articles)
        self.assertEqual(result, expected_article)

    def test_categorize_text_article_3(self):
        text = "Todo individuo tiene derecho a la vida."
        expected_article = 3
        result = categorize_text(text, self.articles)
        self.assertEqual(result, expected_article)

    def test_categorize_text_no_match(self):
        text = "Este texto no está relacionado con ningún artículo."
        expected_article = None
        result = categorize_text(text, self.articles)
        self.assertEqual(result, expected_article)

if __name__ == '__main__':
    unittest.main()