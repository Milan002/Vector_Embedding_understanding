# Vector Embeddings Understanding with Gemini

This project demonstrates the implementation and understanding of vector embeddings using Google's Gemini Embedding model. The project is based on the research paper "Gemini Embedding: Generalizable Embeddings from Gemini" and explores semantic similarity calculations using cosine similarity.

## 📚 Research Paper

This project is inspired by the research paper:
**[Gemini Embedding: Generalizable Embeddings from Gemini](https://arxiv.org/pdf/2503.07891)**

![Google Paper](images/google_paper.png)

### Paper Summary

Gemini Embedding is a unified embedding model built on top of Google's Gemini LLM. By initializing from Gemini and applying a two-stage training pipeline (pre-finetuning + fine-tuning) with contrastive objectives, model soup, synthetic data, filtering, and hard negative mining, the authors produce embeddings that generalize very well. The model achieves state-of-the-art performance across multilingual, English, and code benchmarks (via MMTEB, XOR-Retrieve, XTREME-UP), especially excelling in classification, clustering, and retrieval tasks. Future work includes expanding to multi-modal embeddings and improving robustness.

## 🎯 Project Overview

The project focuses on:
- Understanding vector embeddings using Google's Gemini model
- Implementing cosine similarity calculations
- Exploring semantic relationships between different text phrases

![Vector Embedding Understanding](images/vector_embedding_understanding.png)

## 🚀 Features

- **Text Embedding Generation**: Convert text phrases into high-dimensional vector representations
- **Cosine Similarity Calculation**: Measure semantic similarity between different text embeddings
- **Comparative Analysis**: Analyze similarity scores between related concepts
- **Real-world Examples**: Demonstrate embeddings with healthcare-related terms

## 📋 Requirements

```
google-genai
python-dotenv
numpy
```

## 🛠️ Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Vector_embeddings_Understading
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Set up your environment variables:
   - Create a `.env` file in the project root
   - Add your Google GenAI API key:
```
API_KEY=your_google_genai_api_key_here
```

## 💻 Usage

The project is implemented in a Jupyter notebook (`vector_embed.ipynb`) with the following main components:

### 1. Setup and Configuration
```python
from google.genai import types
from google import genai
from dotenv import load_dotenv
import numpy as np
import os

# Load API key
load_dotenv()
API_KEY = os.getenv("API_KEY")

# Initialize client
client = genai.Client(
    api_key=API_KEY, 
    http_options=types.HttpOptions(api_version="v1alpha")
)
```

### 2. Generate Embeddings
```python
word = "health care"

response = client.models.embed_content(
    model='gemini-embedding-001',
    contents=word,
)

word_embedding = response.embeddings[0].values
```

### 3. Calculate Cosine Similarity
```python
def calculate_cosine_similarity_numpy(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0
    
    return dot_product / (norm_vec1 * norm_vec2)
```

## 📊 Example Results

The project demonstrates semantic similarity calculations between healthcare-related terms:

- **"medical insurance" vs "health care"**: ~64.27% similarity
- **"customer care" vs "health care"**: ~57.45% similarity
- **"hospital care" vs "health care"**: ~69.05% similarity

These results show that "hospital care" has the highest semantic similarity to "health care", which aligns with human intuition about these concepts.

## 🔍 Key Concepts Explored

### Vector Embeddings
- High-dimensional numerical representations of text
- Capture semantic meaning and relationships
- Enable mathematical operations on text data

### Cosine Similarity
- Measures the cosine of the angle between two vectors
- Values range from -1 to 1 (or 0 to 1 for normalized vectors)
- Higher values indicate greater semantic similarity

### Gemini Embedding Model
- Google's state-of-the-art embedding model
- Provides generalizable embeddings across various domains
- Supports multiple languages and contexts

## 🧪 Experimentation

The notebook allows for easy experimentation with different text phrases. You can:

1. Modify the input text in the embedding generation cells
2. Compare similarity scores between different concept pairs
3. Explore semantic relationships in various domains
4. Analyze the dimensionality and properties of the embeddings

## 📈 Applications

This project demonstrates foundations for:
- **Semantic Search**: Finding similar documents or content
- **Recommendation Systems**: Suggesting related items based on similarity
- **Text Classification**: Grouping similar content
- **Natural Language Understanding**: Analyzing text relationships

## 🔧 Technical Details

- **Embedding Dimension**: The Gemini model produces high-dimensional vectors
- **Model**: `gemini-embedding-001`
- **API Version**: `v1alpha`
- **Similarity Metric**: Cosine similarity using NumPy

## 📝 Notes

- Ensure you have a valid Google GenAI API key
- The project uses the alpha version of the API, which may have limitations
- Embedding dimensions and model capabilities may vary based on the API version

## 🤝 Contributing

Feel free to contribute to this project by:
- Adding new similarity metrics
- Exploring different domains and use cases
- Improving visualization of embeddings
- Adding performance benchmarks

## 📄 License

This project is for educational and research purposes. Please refer to Google's API terms of service for usage guidelines.

## 📚 References

- [Gemini Embedding: Generalizable Embeddings from Gemini](https://arxiv.org/pdf/2503.07891)
- [Google GenAI Documentation](https://ai.google.dev/)
- [Cosine Similarity in NLP](https://en.wikipedia.org/wiki/Cosine_similarity)