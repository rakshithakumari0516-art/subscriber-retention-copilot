# Tata Play – Subscriber Retention & Support Copilot

## Overview
A subscriber churn prediction and support copilot using synthetic subscriber, recharge, policy and support-ticket data.

## Reproduce
1. Create a Python 3.11 or 3.12 virtual environment.
2. Install dependencies using `pip install -r requirements.txt`.
3. Run `python generate_data.py`.
4. Run the Part A, B, C and D scripts in the `src` folder.
5. Run `python src/copilot.py` to generate retention briefs.

The supplied generate_data.py and mock_llm.py are used unchanged. The default LLM mode is the offline mock. Optional live mode uses LLM_MODE=live and an OPENROUTER_API_KEY environment variable. No API key is stored in this repository.

## Part A
- Cleaned 2,400 subscriber records and 12,985 recharge records.
- Created a SQLite database and SQL analysis queries.
- Observed churn: 514 subscribers (21.42%).

## Part B
- Built and evaluated churn prediction models.
- Used stratified train, validation and test splits.
- Saved the trained model and 480 test predictions.
- Business costs: INR 1,200 per missed churner and INR 300 per unnecessary offer.

## Part C
- Identified four customer segments: Engaged, Loyal, Premium and At-Risk.
- Compared spend prediction models.
- Generated a top-15 retention priority list.

## Part D
- Implemented policy retrieval using ChromaDB and sentence-transformer embeddings.
- Few-shot ticket classification accuracy: 97.26% (142/146).
- Processed 150 tickets: 118 valid first try, 28 valid after retry, 4 manual review.
- Generated 15 validated retention briefs using the offline mock LLM.

## Limitations and Next Steps
- The dataset is synthetic and may not represent real subscriber behaviour.
- Model performance may change on future or real-world data.
- The offline mock LLM is not equivalent to a production language model.
- Retrieval quality depends on policy coverage, chunk size and similarity threshold.
- Retention offers should be reviewed by support staff before being sent.
- Future work includes model monitoring, new-period evaluation and approved production data.
