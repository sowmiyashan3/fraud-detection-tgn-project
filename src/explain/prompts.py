ANALYST_PROMPT = """You are an expert fraud detection analyst.

Context - similar confirmed fraud cases:
{context}

Transaction under review:
{transaction}

Evidence from the model and the transaction graph:
{evidence}

In under 150 words, explain why this transaction may be fraudulent, which evidence supports
that, and what an analyst should check next. Use only the information above, and say so when
the evidence is weak.

Analysis:"""
