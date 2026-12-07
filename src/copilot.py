
import json
import sys
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import chromadb

from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field
from typing import Literal

import sys
sys.path.insert(0, "/content/subscriber-retention-copilot")

import mock_llm
from llm_client import call_llm


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def load_policy_collection():
    """Build a searchable collection from the policy documents."""
    client = chromadb.Client()
    collection = client.create_collection(
        name="retention_policies",
        metadata={"hnsw:space": "cosine"}
    )

    model = SentenceTransformer("all-MiniLM-L6-v2")
    documents = []
    metadatas = []
    ids = []

    for path in sorted((PROJECT / "data/policies").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        chunks = [
            text[i:i + 400]
            for i in range(0, len(text), 340)
        ]

        for number, chunk in enumerate(chunks):
            ids.append(f"{path.name}_{number}")
            documents.append(chunk)
            metadatas.append({"source": path.name})

    embeddings = model.encode(documents).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    return collection, model


def get_recharge_features(subscriber_id, conn):
    """Calculate recharge features for the six-month window."""
    query = """
        SELECT recharge_date, status
        FROM recharges
        WHERE subscriber_id = ?
          AND recharge_date >= '2025-10-01'
          AND recharge_date <= '2026-03-31'
    """

    recharge = pd.read_sql_query(query, conn, params=(subscriber_id,))

    if recharge.empty:
        return {
            "n_success_6m": 0,
            "n_failed_6m": 0,
            "recency_days": np.nan
        }

    recharge["status"] = recharge["status"].astype(str).str.lower()
    recharge["recharge_date"] = pd.to_datetime(
        recharge["recharge_date"], errors="coerce"
    )

    successful = recharge[recharge["status"] == "success"]

    recency = np.nan
    if not successful.empty:
        last_date = successful["recharge_date"].max()
        recency = (pd.Timestamp("2026-03-31") - last_date).days

    return {
        "n_success_6m": int((recharge["status"] == "success").sum()),
        "n_failed_6m": int((recharge["status"] == "failed").sum()),
        "recency_days": recency
    }


def retrieve_policy(collection, model, query, k=3):
    embedding = model.encode([query]).tolist()[0]

    result = collection.query(
        query_embeddings=[embedding],
        n_results=k
    )

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]

    return list(zip(documents, metadatas))


def build_brief(subscriber_id, subscribers, model, collection, embedding_model, conn):
    """Create one validated retention brief."""

    row = subscribers[
        subscribers["subscriber_id"] == subscriber_id
    ]

    if row.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    row = row.iloc[0]

    recharge_features = get_recharge_features(subscriber_id, conn)

    features = {
        name: row[name]
        for name in model.feature_names_in_
        if name in row.index
    }

    features.update(recharge_features)

    feature_df = pd.DataFrame(
        [[features[name] for name in model.feature_names_in_]],
        columns=model.feature_names_in_
    )

    probability = float(model.predict_proba(feature_df)[0][1])

    if probability >= 0.40:
        risk_band = "High"
    elif probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    segment = (
        segment_row.iloc[0]["segment_name"]
        if not segment_row.empty else "Unknown"
    )

    tenure = int(row["tenure_months"])
    failed = recharge_features["n_failed_6m"]

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and {failed} failed recharges"
    )

    retrieved = retrieve_policy(
        collection, embedding_model, query, k=3
    )

    policy_context = "\n\n".join(
        f"[{metadata['source']}]\n{document}"
        for document, metadata in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Create one JSON object only. "
                "Use only the supplied policy context. "
                "Do not invent offers or policy sources. "
                "Follow the required output fields."
            )
        },
        {
            "role": "user",
            "content": (
                f"FACTS:\n"
                f"subscriber_id: {subscriber_id}\n"
                f"risk_band: {risk_band}\n"
                f"tenure_months: {tenure}\n"
                f"failed_recharges_6m: {failed}\n"
                f"segment: {segment}\n\n"
                f"POLICY CONTEXT:\n{policy_context}\n\n"
                f"Return JSON with subscriber_id, risk_band, "
                f"recommended_action, policy_source."
            )
        }
    ]

    from pydantic import ValidationError

    brief = None

    for attempt in range(3):
        response = call_llm(messages)

        try:
            data = json.loads(response)
            brief = RetentionBrief.model_validate(data)
            break
        except Exception as error:
            if attempt < 2:
                messages.append({
                    "role": "assistant",
                    "content": response
                })
                messages.append({
                    "role": "user",
                    "content": f"VALIDATION ERROR: {error}"
                })

    if brief is None:
        return {
            "subscriber_id": subscriber_id,
            "status": "manual_review",
            "probability": probability
        }

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID mismatch")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band mismatch")

    if brief.policy_source not in {
        metadata["source"] for _, metadata in retrieved
    }:
        raise ValueError("Unsupported policy source")

    return {
        "subscriber_id": subscriber_id,
        "status": "valid",
        "churn_probability": probability,
        "risk_band": risk_band,
        "segment": segment,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "brief": brief.model_dump()
    }


if __name__ == "__main__":
    subscribers = pd.read_csv(PROJECT / "data/clean/subscribers.csv")
    segments = pd.read_csv(PROJECT / "outputs/segments.csv")
    priority = pd.read_csv(PROJECT / "outputs/retention_priority.csv")

    model = joblib.load(PROJECT / "outputs/churn_model.joblib")
    collection, embedding_model = load_policy_collection()

    conn = sqlite3.connect(PROJECT / "data/tataplay.db")
    mock_llm.reset()

    output_path = PROJECT / "outputs/retention_briefs.jsonl"

    results = []

    for subscriber_id in priority["subscriber_id"].astype(str):
        try:
            result = build_brief(
                subscriber_id,
                subscribers,
                model,
                collection,
                embedding_model,
                conn
            )
        except Exception as error:
            result = {
                "subscriber_id": subscriber_id,
                "status": "error",
                "error": str(error)
            }

        results.append(result)

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    conn.close()

    print("Retention briefs:", len(results))
    print("Status counts:")
    print(pd.Series([r["status"] for r in results]).value_counts())
    print("Saved:", output_path)
