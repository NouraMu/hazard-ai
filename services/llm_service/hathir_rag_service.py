import pandas as pd
import numpy as np
import json
import faiss
import os
from openai import OpenAI

client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

class HathirRAGService:
    def __init__(self, csv_filename="SAUDI_HAZARD.csv"):
        # Get the directory where this script is located
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.csv_filepath = os.path.join(current_dir, csv_filename)
        
        self.df = None
        self.documents = []
        self.metadatas = []
        self.embeddings_array = None
        self.faiss_index = None
        self.embedding_model = EMBEDDING_MODEL
        self.llm_model = LLM_MODEL
        
        self._initialize()
    
    def _initialize(self):
        """Initialize the RAG service by loading data and creating index"""
        print("Initializing Hathir RAG Service...")
        self.df = self._load_saudi_hazard_data()
        self.documents, self.metadatas = self._prepare_documents_with_metadata()
        self._create_embeddings_and_index()
        print("Hathir RAG Service ready!")
    
    def _load_saudi_hazard_data(self):
        """Load Saudi hazard CSV and convert to documents with JSON metadata."""
        if not os.path.exists(self.csv_filepath):
            raise FileNotFoundError(f"CSV file not found at: {self.csv_filepath}")
        
        df = pd.read_csv(self.csv_filepath)
        print(f"Loaded {len(df)} hazard records from {self.csv_filepath}")
        print(f"Columns: {list(df.columns)}")
        print(f"Regions: {df['Region'].unique().tolist()}")
        print(f"Hazards: {df['Hazard'].unique().tolist()}")
        return df
    
    def _prepare_documents_with_metadata(self):
        """Convert DataFrame rows to documents with JSON metadata."""
        documents = []
        metadatas = []
        
        for idx, row in self.df.iterrows():
            content = f"{row['Region']} - {row['Hazard']} ({row['Severity']}): {row['Notes']}"
            
            metadata = {
                "region": row['Region'],
                "hazard": row['Hazard'],
                "severity": row['Severity'],
                "severity_code": int(row['Severity_code']),
                "lat": float(row['lat']),
                "lon": float(row['lon']),
                "original_index": idx
            }
            
            documents.append(content)
            metadatas.append(metadata)
        
        print(f"Total documents: {len(documents)}")
        print(f"\nExample document:")
        print(f"Content: {documents[0][:100]}...")
        print(f"\nMetadata (as JSON):")
        print(json.dumps(metadatas[0], indent=2))
        
        return documents, metadatas
    
    def _get_embeddings_batch(self, texts, batch_size=100):
        """Get embeddings for texts in batches"""
        all_embeddings = []
        total_batches = (len(texts) - 1) // batch_size + 1
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_num = i // batch_size + 1
            print(f"Processing batch {batch_num}/{total_batches}...")
            
            response = client.embeddings.create(
                input=batch,
                model=self.embedding_model
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def _create_embeddings_and_index(self):
        """Create embeddings and FAISS index"""
        print("Creating embeddings for all documents...")
        embeddings = self._get_embeddings_batch(self.documents)
        self.embeddings_array = np.array(embeddings).astype('float32')
        
        print(f"\nEmbeddings created!")
        print(f"Total embeddings: {len(embeddings)}")
        print(f"Embedding dimension: {self.embeddings_array.shape[1]}")
        
        dimension = self.embeddings_array.shape[1]
        self.faiss_index = faiss.IndexFlatL2(dimension)
        self.faiss_index.add(self.embeddings_array)
        
        print("FAISS Vector Store created")
        print(f"Total vectors: {self.faiss_index.ntotal}")
        print(f"Dimension: {dimension}")
    
    def _embed_query(self, query):
        """Embed a single query"""
        response = client.embeddings.create(
            input=query,
            model=self.embedding_model
        )
        return np.array(response.data[0].embedding).astype('float32')
    
    def _similarity_search(self, query, k=5):
        """Search for similar documents"""
        query_embedding = self._embed_query(query).reshape(1, -1)
        distances, indices = self.faiss_index.search(query_embedding, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                results.append({
                    "content": self.documents[idx],
                    "metadata": self.metadatas[idx],
                    "distance": float(dist)
                })
        
        return results
    
    def _detect_language(self, text):
        """
        Simple language detection based on character ranges.
        Returns 'arabic' if Arabic characters are found, otherwise 'english'.
        """
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF' or '\u0750' <= c <= '\u077F')
        return 'arabic' if arabic_chars > len(text) * 0.3 else 'english'
    
    def _create_prompt(self, query, context_docs):
        """Create a conversational prompt with strict language matching."""
        user_language = self._detect_language(query)
        
        context_parts = []
        for doc in context_docs:
            meta = doc['metadata']
            context_parts.append(
                f"- Region: {meta['region']}\n"
                f"  Hazard: {meta['hazard']}\n"
                f"  Severity: {meta['severity']}\n"
                f"  Details: {doc['content']}"
            )
        
        context = "\n\n".join(context_parts)
        
        if user_language == 'arabic':
            lang_instruction = """المستخدم يكتب بالعربية. يجب أن ترد بالعربية فقط.

إذا كانت هذه تحية أو سؤال "من أنت"، قدم نفسك:
"مرحباً! أنا حاذر، مساعدك للمعلومات عن المخاطر الطبيعية في المملكة العربية السعودية. كيف يمكنني مساعدتك اليوم?"""
        else:
            lang_instruction = """The user is writing in ENGLISH. You MUST respond ENTIRELY in ENGLISH only.

If this is a greeting or "who are you" question, introduce yourself:
"Hello! I'm Hathir, your Saudi Arabia natural hazard information assistant. How can I help you today?"""
        
        prompt = f"""{lang_instruction}

You are Hathir, a friendly hazard information assistant for Saudi Arabia.

YOUR PERSONALITY:
Warm, helpful, and conversational
You care about keeping people safe and informed
You explain technical information in an accessible way
You offer helpful follow-up suggestions

CONTENT RULES:
Base your answers on the hazard data provided below
Be accurate about severity levels
If information is not in the data, say so honestly
For high-severity hazards, emphasize proper planning

SAUDI ARABIA HAZARD DATA:
{context}

USER'S MESSAGE:
{query}

RESPOND IN {'ARABIC' if user_language == 'arabic' else 'ENGLISH'} ONLY:
"""
        return prompt, user_language
    
    def _generate_answer(self, prompt, user_language='english'):
        """Generate answer with language-appropriate system prompt."""
        if user_language == 'arabic':
            system_msg = "أنت حاذر، مساعد ودود للمعلومات عن المخاطر الطبيعية في السعودية. رد بالعربية فقط."
        else:
            system_msg = "You are Hathir, a friendly Saudi Arabia hazard assistant. Respond in English only."
        
        response = client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=600
        )
        return response.choices[0].message.content
    
    def query(self, user_query, k=5):
        """
        Main query method for the RAG agent.
        
        Args:
            user_query: User's question
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer, language, and sources
        """
        print(f"Query: {user_query}")
        
        user_language = self._detect_language(user_query)
        print(f"Detected language: {user_language}")
        
        print("Retrieving relevant hazard data...")
        context_docs = self._similarity_search(user_query, k=k)
        
        print("Creating prompt...")
        prompt, user_language = self._create_prompt(user_query, context_docs)
        
        print("Generating response...")
        answer = self._generate_answer(prompt, user_language)
        
        return {
            "query": user_query,
            "answer": answer,
            "language": user_language,
            "sources": [doc['metadata'] for doc in context_docs]
        }
    
    def chat(self, message):
        """
        Simple chat interface for Gradio.
        
        Args:
            message: User's message
            
        Returns:
            Answer string
        """
        if not message.strip():
            return "Please enter a question. / الرجاء إدخال سؤال."
        
        result = self.query(message, k=5)
        return result['answer'].strip()
