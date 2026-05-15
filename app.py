import os
import streamlit as st
from haystack import Pipeline
from haystack_integrations.document_stores.elasticsearch import ElasticsearchDocumentStore
from haystack_integrations.components.retrievers.elasticsearch import ElasticsearchBM25Retriever
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import HuggingFaceAPIChatGenerator

ES_CLOUD_ID = os.environ.get("ES_CLOUD_ID")
ES_API_KEY  = os.environ.get("ES_API_KEY")
INDEX_NAME  = "transcripts_sentence"

@st.cache_resource
def build_rag_pipeline():
    document_store = ElasticsearchDocumentStore(
        hosts=None, cloud_id=ES_CLOUD_ID, api_key=ES_API_KEY, index=INDEX_NAME
    )
    template = """
{% message role="system" %}
You are a helpful teaching assistant for CS 639 (Data Management for Data Science) at UW-Madison.
Answer questions using only the provided course transcript excerpts.
{% endmessage %}
{% message role="user" %}
Context:
{% for document in documents %}
    {{ document.content }} [Score: {{ document.score | round(3) }}]
{% endfor %}

Question: {{ query }}
{% endmessage %}
"""
    pipeline = Pipeline()
    pipeline.add_component(
        "retriever",
        ElasticsearchBM25Retriever(document_store=document_store, top_k=3),
    )
    pipeline.add_component("prompt_builder", ChatPromptBuilder(template=template))
    pipeline.add_component(
        "llm",
        HuggingFaceAPIChatGenerator(
            api_type="serverless_inference_api",
            api_params={"model": "meta-llama/Llama-3.2-1B-Instruct"},
        ),
    )
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder.prompt", "llm.messages")
    return pipeline


rag_pipeline = build_rag_pipeline()

st.title("CS 639 Course Chatbot")
st.caption("RAG-powered Q&A · Elasticsearch · Haystack · Llama-3.2-1B")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask a question about the course material…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    result = rag_pipeline.run(
        {"prompt_builder": {"query": prompt}, "retriever": {"query": prompt}}
    )
    try:
        response_text = result["llm"]["replies"][0].content
    except AttributeError:
        response_text = result["llm"]["replies"][0].text

    retrieved_docs = result.get("retriever", {}).get("documents", [])
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    st.chat_message("assistant").write(response_text)

    if retrieved_docs:
        with st.expander("📄 Top 3 Retrieved Documents (BM25 Scores)"):
            for i, doc in enumerate(retrieved_docs):
                st.markdown(
                    f"**Document {i+1}** — Source: `{doc.meta.get('source', 'N/A')}` "
                    f"| Chunk: `{doc.meta.get('chunk_id', 'N/A')}` "
                    f"| **BM25 Score: {doc.score:.3f}**"
                )
                st.write(doc.content)
                st.divider()
